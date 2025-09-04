## Command To test this model locally

+ Prepare Model First

```bash
python prep.py \
  --raw_data /<path-to>/index.csv \
  --train_data outputs/train \
  --val_data outputs/val \
  --test_data outputs/test \
  --metadata_output outputs/meta
```

+ Train Model Second

```bash
python train.py \
  --train_data outputs/train \
  --metadata_input outputs/meta \
  --model_output outputs/model
```

+ Evaluate Model Third

```bash
python evaluate.py \
  --model_name coffee-model \
  --model_input outputs/model \
  --test_data outputs/test \
  --metadata_input outputs/meta \
  --evaluation_output outputs/eval \
  --runner LocalRunner
```

+ Register Model Fourth 

```bash
python register.py \0
  --model_name coffee-model \
  --model_path outputs/model \
  --evaluation_output outputs/eval \
  --model_info_output_path outputs/info
```
