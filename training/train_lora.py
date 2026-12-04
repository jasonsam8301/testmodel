"""Train an attention LoRA on a local Qwen3-Coder-Next model snapshot."""
import argparse
import json
from pathlib import Path


def load_examples(path):
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        messages = json.loads(line)["messages"]
        if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
            raise ValueError(f"Expected a user and assistant turn on line {number}")
        if any(not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
            raise ValueError(f"Empty message on line {number}")
        records.append({"prompt": messages[:1], "completion": messages[1:]})
    if not records:
        raise ValueError("No training examples")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("examples.jsonl"))
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = load_examples(args.data)
    if args.check_data:
        print(f"{len(records)} SFT examples")
        return
    if not args.model_dir or not args.model_dir.is_dir() or not args.output:
        parser.error("Training requires a local --model-dir and a new --output directory")
    if args.output.exists():
        parser.error("Choose a new output directory for each adapter version")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This recipe requires a GPU with BF16 support")
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16,
                                                local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    adapter = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                         task_type="CAUSAL_LM")
    config = SFTConfig(output_dir=str(args.output), max_length=2048, learning_rate=1e-4,
                       per_device_train_batch_size=1, num_train_epochs=1, bf16=True,
                       gradient_checkpointing=True, completion_only_loss=True,
                       logging_steps=1, save_strategy="no", report_to="none")
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=config,
                         train_dataset=Dataset.from_list(records), peft_config=adapter)
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
