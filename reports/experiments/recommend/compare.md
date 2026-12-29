# 四种推荐算法对照

## 1. 固定协议

- 数据：320 用户 × 60 内容；训练交互 4320，测试交互 970。
- 留出：按用户 8:2，seed=42；候选池共 14880 个 Rtr==0 候选。
- 冷启动：training interactions < 3，共 20 人。
- 所有模型使用同一 TopK=10；测试集不参与训练、候选生成或选参。

## 2. 四算法对照

| 算法 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.1278 | 0.4216 | 0.0300 | 20 | 0.0001 |
| ItemKNN | 0.2153 | 0.7103 | 0.0450 | 20 | 0.0007 |
| MF | 0.1781 | 0.5876 | 0.0200 | 20 | 1.1376 |
| SocialMF | 0.1959 | 0.6464 | 0.0400 | 20 | 1.3161 |

排名口径：p@10 降序，r@10 降序，cold_p@10 降序，耗时升序；最后按算法名。

1. **ItemKNN**：P@10=0.2153，R@10=0.7103，冷启动 P@10=0.0450
2. **SocialMF**：P@10=0.1959，R@10=0.6464，冷启动 P@10=0.0400
3. **MF**：P@10=0.1781，R@10=0.5876，冷启动 P@10=0.0200
4. **Popularity**：P@10=0.1278，R@10=0.4216，冷启动 P@10=0.0300

## 3. 模型配置

| 模型 | 配置 |
|---|---|
| Popularity | Rtr 物品流行度；不学习参数 |
| ItemKNN | topk=30；余弦物品相似度 |
| MF | k=16、epochs=40、lr=0.01、lam=0.05、seed=42 |
| SocialMF | k=16、epochs=40、lr=0.01、lam=0.05、alpha=0.6、seed=42；social_factor=2.0、normalize_social=False、folding_in=False；使用第 15 个提交修复后的符号 |

SocialMF 的两个额外开关均显式关闭，不使用第 16/17 个提交新增的路径。

## 4. 基线核对

- 基线来源：`reports/recommend.json`（第 15 个提交修复 SocialMF 符号后的当前 reports/recommend.json）。
- 核对的指标：p@10, r@10, cold_p@10, cold_users。
- 指标一致性：**True**；不一致项数：0。
- 耗时随运行环境变化，未纳入指标一致性判断。
- 本次使用当前基线报告，不使用任务书旧基线 0.1528/0.1709。

## 5. 结论

- 在当前固定留出协议、候选池和 TopK=10 下，ItemKNN 的 P@10/R@10 最高，SocialMF 次之，MF 第三，Popularity 最低。
- 冷启动 P@10 的顺序为 ItemKNN > SocialMF > Popularity > MF；所有算法的冷启动用户数均为 20。
- 这是固定协议下的一次对照，不把测试集用于训练或选参，也不对算法做普适性结论。

## 6. 复现

- 命令：`python scripts/exp_recommend.py`。
- 协议输出：protocol.json、protocol.md、candidates.csv（保持不变）。
- 本次新增输出：compare.json、compare.md。