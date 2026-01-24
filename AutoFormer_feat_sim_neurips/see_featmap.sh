python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_sim.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5

python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_sim_from_scratch.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5

python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_sim_dynas.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5



python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_rank_from_scratch.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5

python -m torch.distributed.launch --nproc_per_node=1 --use_env see_featmap_rank.py --data-path /dataset/ILSVRC2012 --gp \
--change_qk --relative_position --mode super --dist-eval --cfg ./experiments/supernet/supernet-T.yaml --epochs 50 --warmup-epochs 0 \
--output ./tmp --batch-size 128 --num_workers 5 \
--supernet_pretrained_path ../autoformer_t_450ep.pth --lr 5e-5
