# Length-of-Stay task
python adapters/lora_trainer.py --task "los" --rank 32 --epochs 10 --lr 5e-5 --windwo 16

# Pancreatic Cancer Diagnosis task
python adapters/lora_trainer.py --task "pan_diag" --rank 32 --epochs 10 --lr 5e-5 --windwo 16

# Anemia Lab task
python adapters/lora_trainer.py --task "anemia" --rank 32 --epochs 10 --lr 5e-5 --windwo 16
