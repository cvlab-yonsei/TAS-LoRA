for active_indices in "0 1 2 3" "0" "1" "2" 
do

indices_path_name=$(echo $active_indices | tr ' ' '_')

    for max_bias in 3
    do

        for lora_warmup_lr in 1e-5 
        do

            for num_experts in 12
            do
                for lora_lr in 5e-4
                do
                    for router_lr in 1e-1
                    do 
                        for router_warmup_epochs in 5
                        do
                            for router_warmup_lr in 0
                            do

                                python -m torch.distributed.launch --nproc_per_node=4 --use_env supernet_train_prenas_aug.py --data-path /dataset/ILSVRC2012 --gp \
                                --change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
                                --output ./results/train_pre_aug_from_autoformer/final_arch_attributes_active_indices_${indices_path_name} \
                                --batch-size 128 --num_workers 0 --lora_rank 8\
                                --supernet_pretrained_path ../autoformer_t_450ep.pth \
                                --router_lr $router_lr  --router_warmup_epochs $router_warmup_epochs --router_warmup_lr $router_warmup_lr \
                                --lora_lr $lora_lr --num_experts $num_experts --lora_warmup_lr $lora_warmup_lr --max_bias $max_bias \
                                --active_indices $active_indices
                            done
                        done
                    done
                done
            done
        done
    done
done

