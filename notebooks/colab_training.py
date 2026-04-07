"""
Balatro Agent — Google Colab Training Reference
Copy each section into a separate Colab cell.
Set runtime to: Runtime → Change runtime type → T4 GPU → Save
"""

# ============ CELL 1: Clone and install ============
# !git clone https://github.com/YOUR_USERNAME/balatro-agent.git
# %cd balatro-agent
# !pip install -e ".[dev]" -q
# import torch
# print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# ============ CELL 2: Mount Google Drive ============
# from google.colab import drive
# drive.mount('/content/drive')
# !mkdir -p "/content/drive/MyDrive/balatro-checkpoints"

# ============ CELL 3: Train ============
# !python scripts/train.py \
#     --deck red \
#     --total-timesteps 3000000 \
#     --seed 42 \
#     --checkpoint-interval 100 \
#     --entropy-coef 0.05 \
#     --entropy-floor 0.001 \
#     --curriculum \
#     --initial-difficulty 0.1 \
#     --difficulty-threshold 0.55 \
#     --difficulty-increment 0.05 \
#     --no-use-q-network \
#     --use-scoring

# ============ CELL 4: Save checkpoints to Drive ============
# !cp -r checkpoints/* "/content/drive/MyDrive/balatro-checkpoints/"
# print("Checkpoints saved to Google Drive!")

# ============ CELL 5: Record replay ============
# !python scripts/record_game.py \
#     --deck red --seed 42 --difficulty 0.85 \
#     --use-scoring \
#     --model-path checkpoints/checkpoint_final.pt \
#     --hidden-dim 32
# !cp replays/*.json "/content/drive/MyDrive/balatro-checkpoints/"

# ============ CELL 6: Auto-save during long training ============
# import threading, time, shutil, os
# def auto_save(interval=600):
#     while True:
#         time.sleep(interval)
#         if os.path.exists("checkpoints"):
#             shutil.copytree("checkpoints", "/content/drive/MyDrive/balatro-checkpoints", dirs_exist_ok=True)
#             print(f"[Auto-save] Checkpoints synced to Drive at {time.strftime('%H:%M:%S')}")
# saver = threading.Thread(target=auto_save, args=(600,), daemon=True)
# saver.start()
