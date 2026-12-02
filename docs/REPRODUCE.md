# 第四节实验复现说明

在仓库根目录执行本文命令。先按仓库首页完成安装。运行 python examples/run_double_vandermonde_benchmark.py --help 可查看入口支持的参数。去掉快速示例中的 --limit 1 即可运行完整留出集。

每组原始算例由代码按对应的随机种子生成。data/experiments 中的 results.csv 是归档的逐例结果，config.json 记录运行参数，summary.json 是已存在的归档汇总。公开包将配置中的输出目录写成相对路径。部分最终结果是由主运行与补跑记录合并得到，两个阶段的原始记录分别保留。

| 论文中的实验 | 数据目录（相对于 data/experiments） | 说明 |
| --- | --- | --- |
| 表 4.1–4.2 留出集 | heldout | 共 45 例 |
| 表 4.1–4.2 结构化主组 | structured-main | 主组 960 例，case_ids.txt 给出原运行顺序 |
| 第 4.3 节四个相近参数的算例 | structured-close | 另列 40 例 |
| 表 4.1–4.3 结构化扩展组 | structured-extension | 1500 例的最终合并记录。原运行和补跑配置分别在 structured-extension-first-run 和 structured-extension-rerun |
| 表 4.1–4.2 一般 Waring 组 | general-waring | 1500 例，正式计算为 8 组初值并在失败后尝试 16 组 |
| 第 4.2 节后续 32 组初值 | general-waring-retry32 | 正式计算后的 50 个失败算例 |
| 表 4.3 一般 Waring 补充组 | general-extension | 700 例中包含 100 个仅记录构造的算例 |
| 表 4.3 困难算例 | difficult-cases | 300 例的最终合并记录，原运行和补跑见 difficult-cases-first-run、difficult-cases-rerun |
| 表 4.4 初值和参数个数对照 | ablation | 60 个算例，每个算例记录四种设置，表 4.4 使用其中三种 |
| 第 4.3 节与代数方法比较 | algebraic-comparison | 27 个原始算例，其中 26 个进入配对比较 |
| 表 4.5 固定参数个数和限时实验 | scale-stress | 80 个计划算例中有 49 条实际运行记录，另 31 例的停止信息见 summary.json |

## 批量求解

以下是结构化主组与一般 Waring 组的运行入口。完整试验可能耗时较长。worker 数量可按复现设备调整，计时实验需同时记录实际的并行设置。

~~~sh
python examples/run_double_vandermonde_benchmark.py --benchmark structured_large_v1 --global-seed 2040 --max-m 5 --max-n 5 --n-starts 8 --catalecticant-guided-pruning --adaptive-multistart --workers 6 --case-id-file data/experiments/structured-main/case_ids.txt --output-dir results/reproduced/structured-main
python examples/run_double_vandermonde_benchmark.py --benchmark general_waring_large_v1 --global-seed 2050 --max-m 4 --max-n 4 --n-starts 8 --retry-n-starts 16 --optimizer-gtol 1e-12 --catalecticant-guided-pruning --adaptive-multistart --workers 16 --output-dir results/reproduced/general-waring
~~~

复现其他组时，按对应配置传入 benchmark、global_seed、max_m、max_n、n_starts 等参数。结构化扩展组和困难算例组的最终 CSV 各合并了一条补跑记录。若做同样的分组复现，可用各补跑目录的 case_ids.txt 指定对应算例。正式求解后对未通过检验的 50 例尝试 32 组初值，可运行下列命令。

~~~sh
python examples/diagnose_general_waring_large_v1_failures_32starts.py --source-results data/experiments/general-waring/results.csv --output-dir results/reproduced/general-waring-retry32
~~~

表 4.5 的八次计算可以在 scale-stress/results.csv 中按 paired_group_id 筛选 ssv1_D_p00 和 ssv1_D_p01。保留项数与数值秩下界估计相等属于数值统计。最少项数的严格判定还需要精确分解和相应的严格下界。

