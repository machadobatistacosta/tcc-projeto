"""Fine‑tuning trainer using QLoRA.

This module provides the `QLoRATrainer` class, which encapsulates
loading a base language model with quantisation, configuring LoRA
adapters and performing supervised fine‑tuning using the PEFT
framework. The trainer prepares a dataset of instruction examples,
handles tokenisation and splits it into train and validation sets.

Note: actual training can be computationally expensive and requires
appropriate hardware (e.g. GPUs). This code defines the steps
necessary to perform QLoRA fine‑tuning but is not executed in the
current environment.
"""

from __future__ import annotations

from typing import Dict, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from bitsandbytes import BitsAndBytesConfig

import json


class QLoRATrainer:
    """Trainer for QLoRA-based fine‑tuning of language models.

    This class sets up a causal language model with 4‑bit quantisation
    and LoRA adapters, converts a list of question/answer examples
    into a Hugging Face Dataset, and runs fine‑tuning using the
    Hugging Face `Trainer`. The dataset should include keys 'text' or
    similar appropriate for language modelling.
    """

    def __init__(self, model_name: str) -> None:
        """Initialises the trainer with a base model.

        Parameters
        ----------
        model_name: str
            The name or path of the base model to load (e.g. "mistral-7b-instruct-v0.3").
        """
        self.model_name = model_name
        self.model: Any = None
        self.tokenizer: Any = None

    def setup_model(self) -> None:
        """Loads the base model with 4‑bit quantisation and applies LoRA.

        This method uses BitsAndBytes to load the model in 4‑bit
        precision and applies LoRA adapters to specified projection
        layers. It also initialises the tokenizer, setting a
        default padding token if necessary.
        """
        # Define quantisation configuration
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        # Load model with quantisation
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            # Ensure a pad token is set; fallback to EOS token
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Configure LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=64,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        )
        # Apply PEFT to model
        self.model = get_peft_model(self.model, lora_config)
        # Display trainable parameters for logging
        self.model.print_trainable_parameters()

    def prepare_dataset(self, qa_data_path: str) -> Dict[str, Dataset]:
        """Prepares a dataset for fine‑tuning.

        Reads a JSON file containing Q&A pairs and converts it into a
        Hugging Face Dataset for training. Each Q&A pair is formatted
        into a single string containing context, question and answer
        tokens, with tags to help the model separate sections.

        Parameters
        ----------
        qa_data_path: str
            Path to a JSON file containing a list of dictionaries with
            keys 'question', 'context' and 'answer'.

        Returns
        -------
        Dict[str, Dataset]
            A dictionary containing training and validation splits.
        """
        with open(qa_data_path, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        formatted_data = []
        for item in qa_data:
            # Format for instruct fine‑tuning: include context and question
            text = (
                f"[CONTEXTO] {item['context']} [PERGUNTA] {item['question']} "
                f"[RESPOSTA] {item['answer']} [FIM]"
            )
            formatted_data.append({'text': text})
        dataset = Dataset.from_list(formatted_data)
        # Tokenise the dataset
        def tokenize_function(example: Dict[str, str]) -> Dict[str, Any]:
            return self.tokenizer(
                example['text'],
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors='pt',
            )
        tokenised = dataset.map(tokenize_function, batched=True)
        # Split into train/test
        return tokenised.train_test_split(test_size=0.1)

    def train(self,
              dataset_path: str,
              output_dir: str = "./qlora_model",
              num_train_epochs: int = 3,
              gradient_accumulation_steps: int = 128,
              learning_rate: float = 1e-4) -> None:
        """Runs fine‑tuning on the prepared dataset.

        Parameters
        ----------
        dataset_path: str
            Path to the JSON file with Q&A pairs.
        output_dir: str
            Directory where the fine‑tuned model will be saved.
        num_train_epochs: int
            Number of training epochs to run.
        gradient_accumulation_steps: int
            Number of gradient accumulation steps to simulate larger
            batch sizes on smaller GPUs.
        learning_rate: float
            Initial learning rate for the optimiser.
        """
        # Prepare the dataset
        datasets = self.prepare_dataset(dataset_path)
        # Define training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            bf16=True,
            logging_steps=50,
            evaluation_strategy="steps",
            eval_steps=500,
            save_steps=1000,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=None,
        )
        # Data collator for language modelling (no masked language modelling)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        # Initialise trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=datasets['train'],
            eval_dataset=datasets['test'],
            data_collator=data_collator,
        )
        # Run training
        trainer.train()
        # Save the trained model
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Modelo fine‑tuned salvo em {output_dir}")


if __name__ == "__main__":
    # Example usage demonstration (not executed in this environment)
    trainer = QLoRATrainer("mistral-7b-instruct-v0.3")
    trainer.setup_model()
    # Suppose you have a QA JSON at 'data/qa_dataset/corporate_qa.json'
    # trainer.train('data/qa_dataset/corporate_qa.json', output_dir='models/qlora_model')
    print("QLoRA trainer initialised.")