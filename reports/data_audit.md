# 数据质量审计报告

**总体结论：PASS**（全部 34 项检查通过）

- 审计脚本：`scripts/check_data.py`
- 所有检查项均为硬检查；任一失败时仍写出本报告，脚本以非 0 退出码结束。
- 可重复性：报告不包含时间戳、随机数或本机环境信息；同一输入重复运行结果应一致。

## 数据摘要

- 可读 CSV：6/6
- 行数：users=320，items=60，interactions=5290，texts=900，social=971，context=5290
- 文本标签：normal=400，ad=190，abuse=170，privacy=140
- label_source：groupA=824，groupB=76；groupB 占比=76/900（8.44%）
- is_noise=1：264/5290（4.99%）
- context.is_evening=1：1333/5290（25.20%）
- social：边数=971，weight范围=0.3—0.999

## 检查明细

| # | 类别 | 检查项 | 结果 | 预期 | 实际 | 说明 |
|---:|---|---|---|---|---|---|
| 1 | 文件与规模 | 六个 CSV 文件可读 (`files_readable`) | PASS | ["users.csv","items.csv","interactions.csv","texts.csv","social.csv","context.csv"] | {"readable":["users.csv","items.csv","interactions.csv","texts.csv","social.csv","context.csv"],"unreadable":[]} | — |
| 2 | 文件与规模 | 六个数据集行数 (`row_counts`) | PASS | {"users":320,"items":60,"interactions":5290,"texts":900,"social":971,"context":5290} | {"users":320,"items":60,"interactions":5290,"texts":900,"social":971,"context":5290} | — |
| 3 | 字段与缺失 | users.csv 必需列齐全 (`users_required_columns`) | PASS | ["user_id","age","dept","device","group_id","signup_day"] | {"present_columns":["user_id","age","dept","device","group_id","signup_day"],"missing_columns":[]} | — |
| 4 | 字段与缺失 | items.csv 必需列齐全 (`items_required_columns`) | PASS | ["item_id","title","category","owner_id","created_ts"] | {"present_columns":["item_id","title","category","owner_id","created_ts"],"missing_columns":[]} | — |
| 5 | 字段与缺失 | interactions.csv 必需列齐全 (`interactions_required_columns`) | PASS | ["user_id","item_id","ts","hour","device","action","dwell_sec","is_noise"] | {"present_columns":["user_id","item_id","ts","hour","device","action","dwell_sec","is_noise"],"missing_columns":[]} | — |
| 6 | 字段与缺失 | texts.csv 必需列齐全 (`texts_required_columns`) | PASS | ["text_id","text","label","label_source"] | {"present_columns":["text_id","text","label","label_source"],"missing_columns":[]} | — |
| 7 | 字段与缺失 | social.csv 必需列齐全 (`social_required_columns`) | PASS | ["src","dst","weight"] | {"present_columns":["src","dst","weight"],"missing_columns":[]} | — |
| 8 | 字段与缺失 | context.csv 必需列齐全 (`context_required_columns`) | PASS | ["user_id","item_id","hour","device","is_evening"] | {"present_columns":["user_id","item_id","hour","device","is_evening"],"missing_columns":[]} | — |
| 9 | 字段与缺失 | users.csv 必需列无空值 (`users_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 10 | 字段与缺失 | items.csv 必需列无空值 (`items_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 11 | 字段与缺失 | interactions.csv 必需列无空值 (`interactions_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 12 | 字段与缺失 | texts.csv 必需列无空值 (`texts_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 13 | 字段与缺失 | social.csv 必需列无空值 (`social_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 14 | 字段与缺失 | context.csv 必需列无空值 (`context_no_missing_values`) | PASS | 0 | {"empty_cells":0,"missing_columns":[],"by_column":[]} | — |
| 15 | 字段与缺失 | texts.label 取值合法 (`texts_labels_valid`) | PASS | ["normal","ad","abuse","privacy"] | {"invalid_rows":0,"invalid_values":[]} | — |
| 16 | 字段与缺失 | texts.label_source 取值合法 (`texts_label_sources_valid`) | PASS | ["groupA","groupB"] | {"invalid_rows":0,"invalid_values":[]} | — |
| 17 | 字段与缺失 | interactions.is_noise 取值合法 (`interactions_is_noise_valid`) | PASS | ["0","1"] | {"invalid_rows":0,"invalid_values":[]} | — |
| 18 | 字段与缺失 | context.is_evening 取值合法 (`context_is_evening_valid`) | PASS | ["0","1"] | {"invalid_rows":0,"invalid_values":[]} | — |
| 19 | 主键与重复 | users.user_id 唯一 (`users_user_id_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 20 | 主键与重复 | items.item_id 唯一 (`items_item_id_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 21 | 主键与重复 | texts.text_id 唯一 (`texts_text_id_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 22 | 主键与重复 | interactions (user_id, item_id) 不重复 (`interactions_user_item_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 23 | 主键与重复 | context (user_id, item_id) 不重复 (`context_user_item_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 24 | 主键与重复 | social 无向边不重复 (`social_undirected_unique`) | PASS | 0 | {"duplicate_rows":0,"distinct_duplicate_keys":0} | — |
| 25 | 主键与重复 | social 无自环 (`social_no_self_loops`) | PASS | 0 | 0 | — |
| 26 | 标签分布 | texts 四类标签分布 (`texts_label_distribution`) | PASS | {"normal":400,"ad":190,"abuse":170,"privacy":140} | {"normal":400,"ad":190,"abuse":170,"privacy":140} | — |
| 27 | 标注噪声 | texts groupB 占比（第二标注组） (`texts_group_b_ratio`) | PASS | 约 8%（允许 6%—10%） | {"groupA":824,"groupB":76,"total":900,"ratio":0.0844,"percent":"8.44%"} | — |
| 28 | 误点噪声 | interactions.is_noise=1 占比 (`interactions_is_noise_ratio`) | PASS | 约 5%（允许 4%—6%） | {"count":264,"total":5290,"ratio":0.0499,"percent":"4.99%"} | — |
| 29 | 社交数据 | social 边数 (`social_edge_count`) | PASS | 971 | 971 | — |
| 30 | 社交数据 | social 的 src/dst 均存在于 users (`social_endpoints_exist`) | PASS | 0 | {"unknown_rows":0,"unknown_endpoint_count":0} | — |
| 31 | 社交数据 | social.weight 合法范围 0—1 (`social_weight_range`) | PASS | weight 可解析且 0 <= weight <= 1 | {"parsed":971,"invalid_numeric":0,"out_of_range":0,"min":0.3,"max":0.999} | — |
| 32 | 情境对齐 | context 与 interactions 行数相同 (`context_row_count_matches_interactions`) | PASS | len(context) == len(interactions) | {"interactions":5290,"context":5290} | — |
| 33 | 情境对齐 | context 与 interactions 的 user_id/item_id/hour/device 逐行一致 (`context_row_alignment`) | PASS | 0 | {"compared_rows":5290,"mismatched_rows":0,"first_mismatch":null} | — |
| 34 | 情境对齐 | context.is_evening == (hour >= 18) (`context_evening_rule`) | PASS | 0 | {"violations":0,"first_violation":null} | — |

## 失败项

无。
