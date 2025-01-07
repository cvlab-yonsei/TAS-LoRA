for topk in 3 5 7
do

for num_experts in 10 
do
    for lora_lr in 5e-4
    do
        for router_lr in 1e-3
        do 
            for router_warmup_epochs in 0
            do
                for router_warmup_lr in 0
                do

                    python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train.py --data-path /dataset/ILSVRC2012 --gp \
                    --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                    --output ./results/train/tmp \
                    --batch-size 128 --num_workers 5 --lora_rank 8\
                    --supernet_pretrained_path ../autoformer_t_450ep.pth \
                    --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                    --lora_lr $lora_lr --num_experts $num_experts --topk $topk --is_noisy

                done
            done
        done
    done
done
done
done