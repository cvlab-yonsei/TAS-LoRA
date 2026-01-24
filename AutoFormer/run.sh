# for lora_warmup_lr in 1e-5
# do

# for num_experts in 12
# do
#     for lora_lr in 5e-4
#     do
#         for router_lr in 1e-1
#         do 
#             for router_warmup_epochs in 5
#             do
#                 for router_warmup_lr in 0
#                 do

#                     python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
#                     --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
#                     --output ./results/train/full_lora_rank_{8_8}_num_experts_{$num_experts}_router_lr_${router_lr}_warmup_epochs_${router_warmup_epochs}_warmup_lr_${router_warmup_lr}_lora_lr_${lora_lr}_lora_warmup_lr_{$lora_warmup_lr}_450ep_pretrained_50ep_train \
#                     --batch-size 128 --num_workers 5 --lora_rank 8\
#                     --supernet_pretrained_path ../autoformer_t_450ep.pth \
#                     --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
#                     --lora_lr $lora_lr --num_experts $num_experts --lora_warmup_lr $lora_warmup_lr
#                 done
#             done
#         done
#     done
# done
# done


python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./autoformer_finetune --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5

python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_sim.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5

python -m torch.distributed.launch --nproc_per_node=1 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./autoformer_finetune --batch-size 128 --num_workers 5 \
--supernet_pretrained_path /home/data_jm/segmenter/segm/model/merged_weights_tiny.pth --lr 5e-5