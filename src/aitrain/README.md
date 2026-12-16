# PraisonAI Train

Fine-tune models from a YAML configuration, validate datasets, and evaluate trained
models with the `aitrain` command.

```sh
python -m pip install aitrain
aitrain --help
```

Save a model and dataset reference in `config.yaml`:

```yaml
model_name: unsloth/Qwen3-8B-unsloth-bnb-4bit
dataset:
  - name: data/train.jsonl
output_dir: runs/first-train
```

Check the settings without starting training:

```sh
aitrain llm -c config.yaml --dry-run
```

The base install supports config previews and dataset checks without a GPU
stack. For training setup, supported backends, and task-specific extras such as
`aitrain[llm]`, see the [PraisonAI Train guide](https://github.com/MervinPraison/PraisonAI/tree/main/src/praisonai-train).

The `aitrain` command uses the official [praisonai-train](https://pypi.org/project/praisonai-train/)
engine. Both commands are available after installation and accept the same arguments.
