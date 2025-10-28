#!/bin/bash

# 创建日志目录
mkdir -p logs

# # 训练 MF 模型
# nohup python train_recommender.py --clear_checkpoints --saveID mf --dataset Beauty --modeltype MF --n_layers 0 --patience 20 --cuda 0 --no_wandb &> logs/beauty_mf.log &

# # 等待 5 秒让第一个任务启动
# sleep 5

# # 训练 LightGCN 模型
nohup python train_recommender.py --clear_checkpoints --saveID lgn --dataset Beauty --modeltype LightGCN --n_layers 2 --patience 20 --cuda 1 --no_wandb &> logs/beauty_lgn.log &

# sleep 5

# # 训练 MultVAE 模型
# nohup python train_recommender.py --clear_checkpoints --saveID vae --dataset Beauty --modeltype MultVAE --n_layers 1 --patience 20 --cuda 2 --no_wandb &> logs/beauty_vae.log &

# sleep 5

# # Pop 模型 (只需要测试，不需要训练)
# nohup python train_recommender.py --test_only --no_wandb --modeltype Pop --dataset Beauty &> logs/beauty_pop.log &

# sleep 5

# # Random 模型 (只需要测试，不需要训练)
# nohup python train_recommender.py --test_only --no_wandb --modeltype Random --dataset Beauty &> logs/beauty_random.log &

# sleep 5

# GRU4Rec 模型
# nohup python train_recommender.py --clear_checkpoints --saveID gru1 --dataset Beauty --modeltype GRU4Rec --patience 20 --cuda 0 --no_wandb &> logs/beauty_GRU4Rec1.log &

sleep 5

# # BERT4Rec 模型
# nohup python train_recommender.py --clear_checkpoints --saveID bert1 --dataset Beauty --modeltype BERT4Rec --patience 20 --cuda 1 --no_wandb &> logs/beauty_BERT4Rec1.log &

sleep 5

# # SASRec 模型
# nohup python train_recommender.py --clear_checkpoints --saveID sas1 --dataset Beauty --modeltype SASRec --patience 20 --cuda 2 --no_wandb &> logs/beauty_SASRec1.log &

# nohup python train_recommender.py --clear_checkpoints --saveID gru2 --dataset Beauty --modeltype GRU4Rec1 --patience 20 --cuda 0 --no_wandb &> logs/beauty_GRU4Rec2.log &


echo "所有模型训练任务已启动！"
echo "可以通过以下命令查看训练进度："
echo "tail -f logs/beauty_*.log"