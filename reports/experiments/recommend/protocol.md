# 推荐实验：固定留出协议与候选集

## 1. 数据与切分

| 项目 | 值 |
|---|---|
| 数据 | 320 用户 × 60 内容；5290 条交互；971 条社交边 |
| 留出 | 按用户 8:2，seed=42；训练 4320 / 测试 970 |
| 有测试交互的用户 | 317 / 320；无测试交互 3 |

## 2. 候选集

- 候选定义：items with Rtr[i, j] == 0 (exclude training interactions)。
- 总候选数：14880；每用户最少 12、最多 60、平均 46.5。
- 零候选用户：0。
- 970 条测试交互是否全部位于候选池：True。

## 3. 冷启动定义

- training interactions < 3；冷启动 20 人，普通用户 300 人。

## 4. 泄漏检查

- train_test_disjoint: True
- train_plus_test_equals_R: True
- all_test_positives_in_candidates: True
- candidate_definition_uses_only_train: True
- test_used_in_candidate_generation: False
- test_used_in_model_training: False

## 5. 复现

- 命令：`python scripts/exp_recommend.py`。
- 输出：protocol.json、protocol.md、candidates.csv。
- 本提交只建立协议，尚未比较推荐模型。