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

from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, AutoModelForCausalLM, get_scheduler
from datasets import load_dataset

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_mem_efficient_sdp(True)


def _get_batch_logps(logits: torch.FloatTensor, labels: torch.LongTensor, average_log_prob: bool = False) -> torch.FloatTensor:
    """
    Compute the log probabilities of the given labels under the given logits.
    
    IMPORTANT: This computes log p(response | prompt) by:
    1. Shifting logits/labels for next-token prediction (standard in causal LM)
    2. Masking out prompt tokens (labels == -100) so we only compute log probs on response
    3. The first response token is predicted from the last prompt token (e.g., "Assistant:")
    
    Args:
        logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
        labels: Labels with -100 for prompt/padding tokens. Shape: (batch_size, sequence_length)
        average_log_prob: If True, return average log prob per token. Otherwise, return sum.

    Returns:
        A tensor of shape (batch_size,) containing the sum/average log probabilities 
        of the response tokens only.
    """
    assert logits.shape[:-1] == labels.shape

    # Shift for next-token prediction: predict position i+1 from position i
    labels = labels[:, 1:].clone()  # What we're predicting
    logits = logits[:, :-1, :]      # What we're predicting from
    
    # Only compute loss on response tokens (non-masked)
    loss_mask = (labels != -100)

    # Replace -100 with dummy value (will be masked out anyway)
    labels[labels == -100] = 0

    # Compute log probability of each token
    per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

    # Sum/average only over response tokens
    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)


def preference_loss(
    policy_chosen_logps: torch.FloatTensor,
    policy_rejected_logps: torch.FloatTensor,
    reference_chosen_logps: torch.FloatTensor,
    reference_rejected_logps: torch.FloatTensor,
    beta: float,
    label_smoothing: float = 0.0,
    reference_free: bool = False
) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """
    Computes the DPO loss for a batch of training samples.
    
    DPO loss: -E[log σ(β * (log π(y_w|x) - log π(y_l|x) - log π_ref(y_w|x) + log π_ref(y_l|x)))]
    
    Where:
    - y_w is the chosen/preferred response
    - y_l is the rejected response  
    - x is the prompt
    - π is the policy model
    - π_ref is the reference model
    - β is the temperature parameter
    
    The logps passed in are ONLY computed over response tokens (prompt tokens are masked),
    so we're computing log π(response | prompt) as required by DPO.
    """
    policy_logratios = policy_chosen_logps - policy_rejected_logps
    reference_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        reference_logratios = 0

    logits = policy_logratios - reference_logratios
    
    if label_smoothing > 0:
        losses = -F.logsigmoid(beta * logits) * (1 - label_smoothing) - F.logsigmoid(-beta * logits) * label_smoothing
    else:
        losses = -F.logsigmoid(beta * logits)

    # Rewards represent how much better the policy is than the reference
    # Positive chosen_rewards = policy prefers chosen more than reference does
    # Negative rejected_rewards = policy prefers rejected less than reference does
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return losses.mean(), chosen_rewards, rejected_rewards


class DPOTrainer:
    """A trainer class for Direct Preference Optimization."""
    def __init__(self, config, policy_model, reference_model, optimizer, scheduler, dataloader, eval_dataloader, device, tokenizer, margin_mean=0, margin_std=0):
        self.config = config
        self.policy_model = policy_model
        self.reference_model = reference_model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.dataloader = dataloader
        self.eval_dataloader = eval_dataloader
        self.device = device
        self.tokenizer = tokenizer

        self.ref_chosen_logps = None
        self.ref_rejected_logps = None
        
        self.batch_counter = 0
        self.example_counter = 0

        self.margin_mean = margin_mean
        self.margin_std = margin_std

    def _concatenated_forward(self, model: nn.Module, batch: dict) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        """Runs the model on a single batch of concatenated chosen and rejected inputs."""
        concatenated_input_ids = torch.cat([batch['chosen_input_ids'], batch['rejected_input_ids']], dim=0).to(self.device)
        concatenated_attention_mask = torch.cat([batch['chosen_attention_mask'], batch['rejected_attention_mask']], dim=0).to(self.device)
        concatenated_labels = torch.cat([batch['chosen_labels'], batch['rejected_labels']], dim=0).to(self.device)

        all_logits = model(concatenated_input_ids, attention_mask=concatenated_attention_mask).logits
        all_logps = _get_batch_logps(all_logits, concatenated_labels, average_log_prob=False)

        batch_size = batch['chosen_input_ids'].shape[0]
        chosen_logps = all_logps[:batch_size]
        rejected_logps = all_logps[batch_size:]
        
        return chosen_logps, rejected_logps

    def _add_noise_to_lora_params(self, model, noise_scale: float = 0.01):
        """Adds Gaussian noise to LoRA parameters of the model."""
        noise_dict = []
        for name, param in model.named_parameters():
            if 'lora' in name.lower():
                noise = torch.randn_like(param) * noise_scale
                param.data.add_(noise)
                noise_dict.append((param, noise))
        return noise_dict
    
    def _remove_noise_from_lora_params(self, noise_dict):
        """Removes the previously added noise from LoRA parameters."""
        for param, noise in noise_dict:
            param.data.sub_(noise)

    def _filter_batch(self, batch: dict) -> dict:
        """Filters a batch using the probabilistic, beta-guided mechanism."""
        with torch.no_grad():
            policy_chosen_logps, policy_rejected_logps = self._concatenated_forward(self.policy_model, batch)
        margins = policy_chosen_logps - policy_rejected_logps

        probs = (1.0 / (math.sqrt(2 * math.pi) * self.margin_std)) * torch.exp(-((margins - self.margin_mean)**2) / (2 * self.margin_std**2))
        probs /= probs.sum()

        num_to_select = int(len(batch['chosen_input_ids']) * self.config.filter_selection_ratio)
        if num_to_select == 0: return None, None
        
        selected_indices = torch.multinomial(probs, num_samples=num_to_select, replacement=False)

        filtered_batch = {}
        for key in batch:
            filtered_batch[key] = batch[key][selected_indices]
            
        return filtered_batch, margins[selected_indices]

    def _get_batch_metrics(self, batch: dict) -> tuple[torch.FloatTensor, dict]:
        """Computes the DPO loss and other metrics for a single batch."""
        policy_chosen_logps, policy_rejected_logps = self._concatenated_forward(self.policy_model, batch)

        with torch.no_grad():
            noise_dict = self._add_noise_to_lora_params(
                self.reference_model, 
                noise_scale=self.config.reference_noise_scale
            )
            
            reference_chosen_logps, reference_rejected_logps = self._concatenated_forward(self.reference_model, batch)
            
            self._remove_noise_from_lora_params(noise_dict)

        self.ref_chosen_logps = reference_chosen_logps
        self.ref_rejected_logps = reference_rejected_logps

        loss, chosen_rewards, rejected_rewards = preference_loss(
            policy_chosen_logps, policy_rejected_logps,
            reference_chosen_logps, reference_rejected_logps,
            beta=self.config.beta, label_smoothing=self.config.label_smoothing
        )

        policy_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        accuracy = (policy_logratios > ref_logratios).float().mean()

        metrics = {
            'accuracy': accuracy.item(),
            'chosen_rewards_mean': chosen_rewards.mean().item(),
            'rejected_rewards_mean': rejected_rewards.mean().item(),
            'reward_margin': (chosen_rewards - rejected_rewards).mean().item(),
        }
        return loss, metrics
    
    def _save_checkpoint(self, msg):
        """Saves a checkpoint of the model and tokenizer."""
        checkpoint_dir = os.path.join(self.config.output_dir, f"checkpoint-{msg}")
        print(f"Saving checkpoint to {checkpoint_dir}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.policy_model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

    def train(self):
        """The main training loop."""
        print("Starting DPO training...")
        self.policy_model.train()
        
        torch.cuda.empty_cache()

        for epoch in range(self.config.num_epochs):
            print(f"--- Epoch {epoch+1}/{self.config.num_epochs} ---")
            for batch in tqdm(self.dataloader):
                if batch is None:
                    continue

                torch.cuda.empty_cache()

                if self.config.use_probabilistic_filter:
                    filtered_batch, batch_margins = self._filter_batch(batch)
                    if filtered_batch is None: continue
                    active_batch = filtered_batch
                else:
                    active_batch = batch

                start_time = time.time()
                
                self.optimizer.zero_grad()
                loss, metrics = self._get_batch_metrics(active_batch)

                if loss is None:
                    continue

                loss.backward(retain_graph=False)
                torch.nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()

                if self.config.use_probabilistic_filter:
                    m = 0.9
                    self.margin_mean = m * self.margin_mean + (1 - m) * batch_margins.mean().item()
                    self.margin_std = m * self.margin_std + (1 - m) * batch_margins.std().item()

                self.batch_counter += 1
                self.example_counter += self.config.batch_size
                
                if self.example_counter % self.config.log_interval_steps == 0:
                    step_time = time.time() - start_time
                    examples_per_second = self.config.batch_size / step_time
                    
                    metrics['loss'] = loss.item()
                    metrics['learning_rate'] = self.scheduler.get_last_lr()[0]
                    metrics['examples_per_sec'] = examples_per_second
                    metrics['epoch'] = epoch + 1
                    metrics['example_counter'] = self.example_counter

                    wandb.log(metrics, step=self.batch_counter)
                    
                    print(f"Update {self.batch_counter} | Examples {self.example_counter} | Metrics: {metrics}")

                    self._save_checkpoint(f"step-{self.batch_counter}")
                    print("Checkpoint saved successfully.")

                if self.example_counter % self.config.eval_interval_steps == 0:
                    self.evaluate(self.eval_dataloader)

                del loss

            if self.config.output_dir and self.config.save_every_epochs and (epoch + 1) % self.config.save_every_epochs == 0:
                self._save_checkpoint(f"epoch-{epoch + 1}")
                print("Checkpoint saved successfully.")

        print("Training finished.")
        if self.config.output_dir:
            self._save_checkpoint("epoch-LATEST")
            wandb.save(f"{self.config.output_dir}/epoch-LATEST")
            print("Final model and tokenizer saved successfully.")

    def evaluate(self, eval_dataloader):
        """Evaluate the policy model on a validation set."""
        self.policy_model.eval()
        all_losses = []
        all_metrics = {
            'accuracy': [],
            'chosen_rewards_mean': [],
            'rejected_rewards_mean': [],
            'reward_margin': [],
        }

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
        wandb.log({
            "eval_chosen_rewards_hist": wandb.Histogram(np.array(all_metrics['chosen_rewards_mean'])),
            "eval_rejected_rewards_hist": wandb.Histogram(np.array(all_metrics['rejected_rewards_mean']))
        }, step=self.batch_counter)

        print(f"Eval | Loss: {avg_loss:.4f} | Metrics: {avg_metrics}")

        self.policy_model.train()
        return avg_loss, avg_metrics


def extract_prompt_and_response_from_hh_rlhf(conversation: str) -> tuple[str, str]:
    """
    Extract prompt and response from HH-RLHF format.
    Returns (prompt, response) where prompt includes up to and including 'Assistant:',
    and response is everything after.
    """
    # Find the last occurrence of '\n\nAssistant:' to split prompt from response
    search_term = '\n\nAssistant:'
    search_idx = conversation.rfind(search_term)
    
    if search_idx == -1:
        # Try without double newline
        search_term = '\nAssistant:'
        search_idx = conversation.rfind(search_term)
        if search_idx == -1:
            search_term = 'Assistant:'
            search_idx = conversation.rfind(search_term)
            if search_idx == -1:
                # If no Assistant found, treat whole thing as prompt with empty response
                return conversation, ""
    
    # Split into prompt (including 'Assistant:') and response
    prompt = conversation[:search_idx + len(search_term)]
    response = conversation[search_idx + len(search_term):]
    
    return prompt, response


def encode_hh_rlhf_example(example, tokenizer, max_length):
    """
    Encodes one HH-RLHF example for DPO training using proper tokenization.
    This ensures correct alignment between prompt and response tokens.
    """
    try:
        chosen_text = example["chosen"].strip()
        rejected_text = example["rejected"].strip()
        
        # Extract prompt and responses (responses should be identical except for content)
        chosen_prompt, chosen_response = extract_prompt_and_response_from_hh_rlhf(chosen_text)
        rejected_prompt, rejected_response = extract_prompt_and_response_from_hh_rlhf(rejected_text)
        
        # Verify prompts match (they should in HH-RLHF)
        if chosen_prompt != rejected_prompt:
            print(f"Warning: Prompts don't match. Using chosen prompt.")
        
        prompt = chosen_prompt
        
        # Tokenize prompt and responses separately for proper alignment
        # add_special_tokens=True for prompt (includes BOS), False for response
        prompt_encodings = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length
        )
        
        chosen_response_encodings = tokenizer(
            chosen_response,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length - len(prompt_encodings['input_ids'])
        )
        
        rejected_response_encodings = tokenizer(
            rejected_response,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length - len(prompt_encodings['input_ids'])
        )
        
        # Concatenate prompt + response tokens manually
        chosen_input_ids = prompt_encodings['input_ids'] + chosen_response_encodings['input_ids']
        chosen_attention_mask = prompt_encodings['attention_mask'] + chosen_response_encodings['attention_mask']
        
        rejected_input_ids = prompt_encodings['input_ids'] + rejected_response_encodings['input_ids']
        rejected_attention_mask = prompt_encodings['attention_mask'] + rejected_response_encodings['attention_mask']
        
        # Pad to max_length
        prompt_len = len(prompt_encodings['input_ids'])
        pad_token_id = tokenizer.pad_token_id
        
        def pad_sequence(seq, max_len, pad_value):
            return seq + [pad_value] * (max_len - len(seq))
        
        chosen_input_ids = pad_sequence(chosen_input_ids, max_length, pad_token_id)
        chosen_attention_mask = pad_sequence(chosen_attention_mask, max_length, 0)
        rejected_input_ids = pad_sequence(rejected_input_ids, max_length, pad_token_id)
        rejected_attention_mask = pad_sequence(rejected_attention_mask, max_length, 0)
        
        # Convert to tensors
        chosen_input_ids = torch.tensor(chosen_input_ids)
        chosen_attention_mask = torch.tensor(chosen_attention_mask)
        rejected_input_ids = torch.tensor(rejected_input_ids)
        rejected_attention_mask = torch.tensor(rejected_attention_mask)
        
        # Create labels - mask prompt tokens and padding
        # Labels should be -100 for prompt tokens and padding, actual token IDs for response
        chosen_labels = chosen_input_ids.clone()
        chosen_labels[:prompt_len] = -100  # Mask prompt
        chosen_labels[chosen_attention_mask == 0] = -100  # Mask padding
        
        rejected_labels = rejected_input_ids.clone()
        rejected_labels[:prompt_len] = -100  # Mask prompt
        rejected_labels[rejected_attention_mask == 0] = -100  # Mask padding
        
        return {
            "chosen_input_ids": chosen_input_ids,
            "chosen_attention_mask": chosen_attention_mask,
            "chosen_labels": chosen_labels,
            "rejected_input_ids": rejected_input_ids,
            "rejected_attention_mask": rejected_attention_mask,
            "rejected_labels": rejected_labels
        }
    except Exception as e:
        print(f"Error processing example: {e}")
        return None


def collate_fn(batch, device):
    """Custom collate function to handle pre-processed batches."""
    batch = [item for item in batch if item is not None]
    if not batch:
        return None

    collated_batch = {}
    for key in batch[0].keys():
        tensors = [item[key].to(device) for item in batch]
        collated_batch[key] = torch.stack(tensors).to(device)
    return collated_batch


if __name__ == '__main__':
    config = SimpleNamespace(
        # --- Model & Data ---
        model_name="openai-community/gpt2-xl",
        dataset_name="Anthropic/hh-rlhf",
        sft_path="/scratch/gilbreth/rai53/sft_runs/gpt2_medium_fine_tuned/sft-output/final/",
        output_dir="/scratch/gilbreth/rai53/simple/dpo-hh-rlhf-output",
        
        # --- General Training ---
        batch_size=4, 
        max_length=512,  # HH-RLHF conversations are typically longer
        learning_rate=1e-6,
        beta=0.1,
        label_smoothing=0.0,
        max_grad_norm=1.0,

        # --- LoRA Config ---
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        
        # --- Reference Model Noise ---
        reference_noise_scale=0.01,

        # --- Logging & Saving ---
        log_interval_steps=100,
        eval_interval_steps=500,
        save_step=10,
        save_every_epochs=None,
        num_epochs=3,

        # --- Filtering ---
        subset_size=60000,
        use_probabilistic_filter=False,
        filter_selection_ratio=0.8,
    )

    wandb.init(
        project="dpo-training",
        name="dpo_gpt2-xl-hh-rlhf-lora-noisy-ref",
        config=vars(config)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Loading HH-RLHF dataset from local cache...")
    # Load from local cache - the dataset should be automatically found
    dataset = load_dataset(config.dataset_name, split="train", cache_dir=os.environ["HF_HOME"])
    eval_dataset = load_dataset(config.dataset_name, split="test", cache_dir=os.environ["HF_HOME"])
    
    print(f"Train dataset size: {len(dataset)}")
    print(f"Test dataset size: {len(eval_dataset)}")
    
    if config.subset_size and config.subset_size < len(dataset):
        dataset = dataset.select(range(config.subset_size))
        print(f"Using subset of {config.subset_size} training examples")
    
    # Use first 5000 examples from test set for evaluation
    if len(eval_dataset) > 5000:
        eval_dataset = eval_dataset.select(range(5000))
    
    # Verify format with first example
    print("\n" + "="*80)
    print("VERIFYING DATA FORMAT")
    print("="*80)
    first_example = dataset[0]
    print(f"\nFirst example from dataset:")
    print(f"Chosen text (first 500 chars):\n{first_example['chosen'][:500]}...")
    print(f"\nRejected text (first 500 chars):\n{first_example['rejected'][:500]}...")
    
    # Test encoding
    test_encoded = encode_hh_rlhf_example(first_example, tokenizer, config.max_length)
    if test_encoded:
        print(f"\n✓ Encoding successful!")
        print(f"Chosen input_ids shape: {test_encoded['chosen_input_ids'].shape}")
        print(f"Chosen labels shape: {test_encoded['chosen_labels'].shape}")
        
        # Verify masking
        prompt_mask_len = (test_encoded['chosen_labels'] == -100).sum().item()
        non_mask_len = (test_encoded['chosen_labels'] != -100).sum().item()
        print(f"\nMasking verification:")
        print(f"  Masked tokens (prompt + padding): {prompt_mask_len}")
        print(f"  Non-masked tokens (response): {non_mask_len}")
        
        # Show first few tokens and labels
        print(f"\nFirst 20 tokens and labels (chosen):")
        for i in range(min(20, len(test_encoded['chosen_input_ids']))):
            token_id = test_encoded['chosen_input_ids'][i].item()
            label = test_encoded['chosen_labels'][i].item()
            token_text = tokenizer.decode([token_id])
            status = "MASKED" if label == -100 else "ACTIVE"
            print(f"  {i:2d}: token={token_id:5d} label={label:5d} [{status}] '{token_text}'")
    else:
        print("✗ Encoding failed!")
        sys.exit(1)
    print("="*80 + "\n")
    
    # Preprocess datasets
    print("Tokenizing datasets...")
    encode_fn = partial(encode_hh_rlhf_example, tokenizer=tokenizer, max_length=config.max_length)
    
    original_size = len(dataset)
    tokenized_dataset = dataset.map(encode_fn, batched=False, remove_columns=dataset.column_names)
    tokenized_dataset = tokenized_dataset.filter(lambda x: x is not None and x['chosen_input_ids'] is not None)
    print(f"Filtered out {original_size - len(tokenized_dataset)} problematic training examples.")
    tokenized_dataset.set_format(type='torch')
    
    original_eval_size = len(eval_dataset)
    eval_tokenized_dataset = eval_dataset.map(encode_fn, batched=False, remove_columns=eval_dataset.column_names)
    eval_tokenized_dataset = eval_tokenized_dataset.filter(lambda x: x is not None and x['chosen_input_ids'] is not None)
    print(f"Filtered out {original_eval_size - len(eval_tokenized_dataset)} problematic eval examples.")
    eval_tokenized_dataset.set_format(type='torch')

    collate_with_device = partial(collate_fn, device=device)
    dataloader = DataLoader(tokenized_dataset, batch_size=config.batch_size, collate_fn=collate_with_device, shuffle=True)
    eval_dataloader = DataLoader(eval_tokenized_dataset, batch_size=config.batch_size, collate_fn=collate_with_device, shuffle=False)
    
    initial_margin_mean = 0.0
    initial_margin_std = 1.0

    if config.use_probabilistic_filter:
        print("Calculating initial statistics for data filtering...")
        initial_model = AutoModelForCausalLM.from_pretrained(config.model_name).to(device)
        sft_state_dict = torch.load(f"{config.sft_path}/policy.pt", map_location=device)
        initial_model.load_state_dict(sft_state_dict['state'])
        initial_model.eval()
        
        all_margins = []
        temp_loader = DataLoader(tokenized_dataset, batch_size=config.batch_size, collate_fn=collate_with_device)
        for batch in tqdm(temp_loader, desc="Calculating Margins"):
            if batch is None: continue
            with torch.no_grad():
                trainer_instance = DPOTrainer(config, initial_model, None, None, None, None, None, device, tokenizer)
                chosen_logps, rejected_logps = trainer_instance._concatenated_forward(initial_model, batch)
            margins = chosen_logps - rejected_logps
            all_margins.extend(margins.cpu().tolist())
        
        initial_margin_mean = np.mean(all_margins)
        initial_margin_std = np.std(all_margins)
        print(f"Initial Margin Stats: Mean = {initial_margin_mean:.4f}, Std = {initial_margin_std:.4f}")
        del initial_model
        torch.cuda.empty_cache()

    print(f"Loading model: {config.model_name}")
    model_dtype = torch.float32
    
    # Load SFT models
    policy_model = AutoModelForCausalLM.from_pretrained(config.sft_path, device_map="auto", torch_dtype=model_dtype)
    reference_model = AutoModelForCausalLM.from_pretrained(config.sft_path, device_map="auto", torch_dtype=model_dtype)
    
    policy_model.config.pad_token_id = tokenizer.pad_token_id
    reference_model.config.pad_token_id = tokenizer.pad_token_id
    
    # Apply LoRA
    if config.use_lora:
        print("Applying LoRA to models...")
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=[
                "c_attn",
                "c_proj",
                "c_fc",
            ],
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        policy_model = get_peft_model(policy_model, lora_config)
        policy_model.print_trainable_parameters()
        
        reference_model = get_peft_model(reference_model, lora_config)
        print(f"LoRA applied with r={config.lora_r}, alpha={config.lora_alpha}")
    
    # Freeze reference model
    for param in reference_model.parameters():
        param.requires_grad = False

    optimizer = AdamW(policy_model.parameters(), lr=config.learning_rate)
    num_training_steps = config.num_epochs * len(dataloader)

    scheduler = get_scheduler(
        name="cosine", 
        optimizer=optimizer, 
        num_warmup_steps=int(0.1 * num_training_steps), 
        num_training_steps=num_training_steps
    )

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
        margin_mean=initial_margin_mean,
        margin_std=initial_margin_std
    )

    trainer.train()
    wandb.finish()
    print("Training complete.")
