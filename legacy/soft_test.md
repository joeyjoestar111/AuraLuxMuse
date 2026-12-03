# Soft Alignment 权重实验报告

## 1. 实验目标

- 固定 hard alignment 主损失权重为 1。
- 将 soft alignment 权重 lambda_same_type 从 0.1 扫描到 0.9（步长 0.1）。
- 每组实验训练 500 epoch，并在验证集上评估 avg_fld。

## 2. 实验设置

- 训练脚本: train_retrieval.py
- 评估脚本: eval_lamp_retrieval.py
- 训练开关: --arch lamp --use_softalign
- 扫描参数: --lambda_same_type in [0.1, 0.2, ..., 0.9]
- 训练轮数: --epochs 500
- 批大小: --batch_size 128
- 结果根目录: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep
- 报告生成时间: 2026-03-12 23:28:38

## 2.1 运行监控快照

- 快照时间: 2026-03-12 23:28:38
- 主流程进程: run_softalign_sweep.sh 正在运行
- 当前训练任务: -
- 当前观测进度: -
- 已完成训练+评估: 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9
- 待完成: -

## 3. 结果总表

| lambda | status | epochs | final_loss | best_loss | avg_fld | R@1 | R@5 | R@10 | MRR | nDCG | margin(pos-hardneg) | margin(pos-negmean) | num_samples | avg_time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | done | 500 | 3.257455 | 2.537364 | 11.851591 | 0.045285 | 0.223250 | 0.338121 | 0.143715 | 0.303435 | -0.236801 | 0.015642 | 8 | 7.450309 |
| 0.2 | done | 500 | 2.392075 | 2.188112 | 6.712591 | 0.091777 | 0.264526 | 0.373736 | 0.190432 | 0.341535 | -0.227478 | 0.031972 | 8 | 7.363864 |
| 0.3 | done | 500 | 2.069373 | 1.944035 | 15.937729 | 0.045508 | 0.248818 | 0.374266 | 0.148945 | 0.309394 | -0.269135 | 0.008043 | 8 | 7.280041 |
| 0.4 | done | 500 | 3.861039 | 3.838727 | 3.687783 | 0.027936 | 0.209314 | 0.285725 | 0.127209 | 0.287806 | -0.115764 | 0.011927 | 8 | 7.349137 |
| 0.5 | done | 500 | 4.033749 | 3.861745 | 10.095723 | 0.062313 | 0.201654 | 0.279743 | 0.143198 | 0.299805 | -0.103998 | 0.013474 | 8 | 7.013751 |
| 0.6 | done | 500 | 2.507942 | 2.471045 | 4.726691 | 0.080376 | 0.261302 | 0.400790 | 0.181996 | 0.336459 | -0.225303 | 0.043058 | 8 | 7.358696 |
| 0.7 | done | 500 | 3.960587 | 3.789739 | 18.705985 | 0.065058 | 0.205041 | 0.307718 | 0.146786 | 0.303708 | -0.088544 | 0.015075 | 8 | 7.360650 |
| 0.8 | done | 500 | 3.798116 | 3.732831 | 3.365891 | 0.041242 | 0.203378 | 0.273745 | 0.128837 | 0.288160 | -0.110863 | 0.010950 | 8 | 6.966484 |
| 0.9 | done | 500 | 1.226637 | 1.210744 | 47.091958 | 0.019636 | 0.127010 | 0.258143 | 0.097279 | 0.260888 | -0.242704 | 0.000234 | 8 | 7.385686 |

## 4. 结论与分析

- 在已完成实验中，最优 soft 权重为 0.8，对应 avg_fld=3.365891。
- 在已完成实验中，最差 soft 权重为 0.9，对应 avg_fld=47.091958。
- 训练终点损失最低的权重为 0.9，final_loss=1.226637。
- R@1 最高的权重为 0.2，recall@1=0.091777。
- nDCG 最高的权重为 0.2，ndcg=0.341535。

## 5. 产物索引

- 已完成组合数: 9/9

### lambda=0.1

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.1/LAMP_SoftAlignment_lambda_0.1.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.1/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.1/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.1/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.1/eval_lambda_0.1.json
- recall@1: 0.045285
- recall@5: 0.223250
- recall@10: 0.338121
- mrr: 0.143715
- ndcg: 0.303435
- avg_margin_pos_vs_hardneg: -0.236801
- avg_margin_pos_vs_negmean: 0.015642
- num_query_pairs: 511

### lambda=0.2

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.2/LAMP_SoftAlignment_lambda_0.2.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.2/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.2/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.2/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.2/eval_lambda_0.2.json
- recall@1: 0.091777
- recall@5: 0.264526
- recall@10: 0.373736
- mrr: 0.190432
- ndcg: 0.341535
- avg_margin_pos_vs_hardneg: -0.227478
- avg_margin_pos_vs_negmean: 0.031972
- num_query_pairs: 511

### lambda=0.3

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.3/LAMP_SoftAlignment_lambda_0.3.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.3/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.3/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.3/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.3/eval_lambda_0.3.json
- recall@1: 0.045508
- recall@5: 0.248818
- recall@10: 0.374266
- mrr: 0.148945
- ndcg: 0.309394
- avg_margin_pos_vs_hardneg: -0.269135
- avg_margin_pos_vs_negmean: 0.008043
- num_query_pairs: 511

### lambda=0.4

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.4/LAMP_SoftAlignment_lambda_0.4.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.4/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.4/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.4/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.4/eval_lambda_0.4.json
- recall@1: 0.027936
- recall@5: 0.209314
- recall@10: 0.285725
- mrr: 0.127209
- ndcg: 0.287806
- avg_margin_pos_vs_hardneg: -0.115764
- avg_margin_pos_vs_negmean: 0.011927
- num_query_pairs: 511

### lambda=0.5

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.5/LAMP_SoftAlignment_lambda_0.5.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.5/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.5/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.5/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.5/eval_lambda_0.5.json
- recall@1: 0.062313
- recall@5: 0.201654
- recall@10: 0.279743
- mrr: 0.143198
- ndcg: 0.299805
- avg_margin_pos_vs_hardneg: -0.103998
- avg_margin_pos_vs_negmean: 0.013474
- num_query_pairs: 511

### lambda=0.6

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.6/LAMP_SoftAlignment_lambda_0.6.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.6/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.6/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.6/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.6/eval_lambda_0.6.json
- recall@1: 0.080376
- recall@5: 0.261302
- recall@10: 0.400790
- mrr: 0.181996
- ndcg: 0.336459
- avg_margin_pos_vs_hardneg: -0.225303
- avg_margin_pos_vs_negmean: 0.043058
- num_query_pairs: 511

### lambda=0.7

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.7/LAMP_SoftAlignment_lambda_0.7.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.7/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.7/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.7/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.7/eval_lambda_0.7.json
- recall@1: 0.065058
- recall@5: 0.205041
- recall@10: 0.307718
- mrr: 0.146786
- ndcg: 0.303708
- avg_margin_pos_vs_hardneg: -0.088544
- avg_margin_pos_vs_negmean: 0.015075
- num_query_pairs: 511

### lambda=0.8

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.8/LAMP_SoftAlignment_lambda_0.8.pth
- train_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.8/train.log
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.8/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.8/loss/train_loss_lamp_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.8/eval_lambda_0.8.json
- recall@1: 0.041242
- recall@5: 0.203378
- recall@10: 0.273745
- mrr: 0.128837
- ndcg: 0.288160
- avg_margin_pos_vs_hardneg: -0.110863
- avg_margin_pos_vs_negmean: 0.010950
- num_query_pairs: 511

### lambda=0.9

- status: done
- checkpoint: /data/dengjunyu/work/LightMuse/all_outputs/LAMP_PAMoE_SoftAlignment_l0.9.pth
- train_log: -
- eval_log: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.9/eval.log
- loss_json: /data/dengjunyu/work/LightMuse/all_outputs/train_loss_lamp_l0.9_ep500.json
- eval_json: /data/dengjunyu/work/LightMuse/all_outputs/softalign_sweep/lambda_0.9/eval_lambda_0.9.json
- recall@1: 0.019636
- recall@5: 0.127010
- recall@10: 0.258143
- mrr: 0.097279
- ndcg: 0.260888
- avg_margin_pos_vs_hardneg: -0.242704
- avg_margin_pos_vs_negmean: 0.000234
- num_query_pairs: 511

