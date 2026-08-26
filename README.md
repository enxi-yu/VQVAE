# VQ-VAE Atom 鲁棒性与局部结构响应实验

本项目研究 VQ-VAE 在 VIL 图像上的离散 Atom 编码特性：

- 对随机 ±1/±2、高斯噪声等无意义微小扰动保持稳定；
- 对局部 Patch 的强度、形状和结构变化产生响应；
- 分析发生替换的 Atom 在 codebook 中是否仍具有较高相似性。

## 模型

- 原模型：`model300 (1).pt`
- Denoise 模型：微小扰动与教师特征一致性训练
- Patch-sensitive v2：加入局部特征 Triplet Loss
- Atom-aware v3：直接约束 Encoder 特征与 codebook Atom 的距离关系

三个新模型均使用同一个原模型初始化，只微调 Encoder，冻结 Decoder、codebook、教师模型和 BN 统计。

## 主要入口

- `finetune_denoise_vqvae_vil.py`：统一训练程序
- `analyze_atom_transition_similarity.py`：Atom 替换相似性分析
- `run_three_model_structural_patch_v2.py`：原模型、Denoise、v2 的结构 Patch 对比
- `run_atom_aware_v3_structural_patch.py`：v3 的结构 Patch 对比
- `generate_four_model_report_cases.py`：生成四模型对比案例和重构图
- `项目成果与后续计划.md`：已有成果、文件用途和后续计划

## 配置文件

- `configs/vqvae_denoise_vil_finetune.json`
- `configs/vqvae_denoise_vil_patch_sensitive_v2.json`
- `configs/vqvae_denoise_vil_atom_aware_v3.json`

## 常用命令

先进行快速检查：

```powershell
python finetune_denoise_vqvae_vil.py -c configs/vqvae_denoise_vil_atom_aware_v3.json --smoke-test
```

正式训练：

```powershell
python finetune_denoise_vqvae_vil.py -c configs/vqvae_denoise_vil_atom_aware_v3.json
```

分析 Atom 替换相似性：

```powershell
python analyze_atom_transition_similarity.py
```

训练结果统一位于 `results/`。完整总结见 `项目成果与后续计划.md`。
