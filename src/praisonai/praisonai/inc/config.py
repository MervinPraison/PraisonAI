def generate_config(
    ollama_save=None,
    huggingface_save=None,
    train=None,
    model_name=None,
    hf_model_name=None,
    ollama_model_name=None,
    model_parameters=None,
    max_seq_length=None,
    load_in_4bit=None,
    lora_r=None,
    lora_target_modules=None,
    lora_alpha=None,
    lora_dropout=None,
    lora_bias=None,
    use_gradient_checkpointing=None,
    random_state=None,
    use_rslora=None,
    loftq_config=None,
    dataset=None,
    dataset_text_field=None,
    dataset_num_proc=None,
    packing=None,
    per_device_train_batch_size=None,
    gradient_accumulation_steps=None,
    warmup_steps=None,
    num_train_epochs=None,
    max_steps=None,
    learning_rate=None,
    logging_steps=None,
    optim=None,
    weight_decay=None,
    lr_scheduler_type=None,
    seed=None,
    output_dir=None,
    quantization_method=None
):
    """Generates the configuration for PraisonAI with dynamic overrides."""

    config = {
        "ollama_save": "false" if ollama_save is None else ollama_save,
        "huggingface_save": "false" if huggingface_save is None else huggingface_save,
        "train": train if train is not None else "true",

        "model_name": model_name or "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "hf_model_name": hf_model_name or None,
        "ollama_model": ollama_model_name or None,
        "model_parameters": model_parameters if model_parameters is not None else "8b",

        "dataset": dataset if dataset is not None else [
            {
                "name": "yahma/alpaca-cleaned",
                "split_type": "train",
                "processing_func": "format_prompts",
                "rename": {"input": "input", "output": "output", "instruction": "instruction"},
                "filter_data": False,
                "filter_column_value": "id",
                "filter_value": "alpaca",
                "num_samples": 20000
            }
        ],

        "dataset_text_field": dataset_text_field if dataset_text_field is not None else "text",
        "dataset_num_proc": dataset_num_proc if dataset_num_proc is not None else 2,
        "packing": packing if packing is not None else False,

        "max_seq_length": max_seq_length if max_seq_length is not None else 2048,
        "load_in_4bit": load_in_4bit if load_in_4bit is not None else True,
        "lora_r": lora_r if lora_r is not None else 16,
        "lora_target_modules": lora_target_modules if lora_target_modules is not None else [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ],
        "lora_alpha": lora_alpha if lora_alpha is not None else 16,
        "lora_dropout": lora_dropout if lora_dropout is not None else 0,
        "lora_bias": lora_bias if lora_bias is not None else "none",
        "use_gradient_checkpointing": use_gradient_checkpointing if use_gradient_checkpointing is not None else "unsloth",
        "random_state": random_state if random_state is not None else 3407,
        "use_rslora": use_rslora if use_rslora is not None else False,
        "loftq_config": loftq_config or None,

        "per_device_train_batch_size": per_device_train_batch_size if per_device_train_batch_size is not None else 2,
        "gradient_accumulation_steps": gradient_accumulation_steps if gradient_accumulation_steps is not None else 2,
        "warmup_steps": warmup_steps if warmup_steps is not None else 5,
        "num_train_epochs": num_train_epochs if num_train_epochs is not None else 1,
        "max_steps": max_steps if max_steps is not None else 10,
        "learning_rate": learning_rate if learning_rate is not None else 2.0e-4,
        "logging_steps": logging_steps if logging_steps is not None else 1,
        "optim": optim if optim is not None else "adamw_8bit",
        "weight_decay": weight_decay if weight_decay is not None else 0.01,
        "lr_scheduler_type": lr_scheduler_type if lr_scheduler_type is not None else "linear",
        "seed": seed if seed is not None else 3407,
        "output_dir": output_dir if output_dir is not None else "outputs",

        "quantization_method": quantization_method if quantization_method is not None else ["q4_k_m"]
    }
    return config