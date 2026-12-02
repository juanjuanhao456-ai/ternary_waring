# 三元齐次多项式 Waring 分解

本仓库提供论文《三元齐次多项式 Waring 分解的稀疏变量投影算法》的 Python 实现及第四节数值实验记录。算法用两组实参数表示归一化线性形中的系数，固定参数时用线性最小二乘确定分解系数，再通过变量投影共同调整参数并逐项删减。源码还包括基于 Hankel 矩阵、商代数和乘法矩阵的对照方法。

## 安装

需要 Python 3.11 或更高版本。解压后在包含 pyproject.toml 的目录运行以下命令。建议先创建并启用虚拟环境。

~~~sh
python -m pip install -e ".[dev]"
python -m pytest -q
~~~

依赖包括 NumPy、SciPy、SymPy，开发依赖包括 pytest。数值实验的运行时间会随硬件和线程设置变化。

## 最小算例

以下三次多项式由三项构造，可写成两项。程序搜索两组参数的个数，并输出求得的参数、系数矩阵和多项式重构误差。

~~~python
from ternary_waring import generate_waring_polynomial
from ternary_waring.double_vandermonde_sparse.mn_search import (
    solve_double_vandermonde_auto_mn,
)

f = generate_waring_polynomial(
    3,
    [1, 6, 1],
    [(1, -1, 1), (1, 0, 1), (1, 1, 1)],
)
result = solve_double_vandermonde_auto_mn(
    f, max_m=2, max_n=1, n_starts=8, seed=2027
)
print("求解成功", result.success)
print("分解项数", result.nnz)
print("b", result.b)
print("c", result.c)
print("Gamma", result.Gamma)
print("多项式重构误差", result.polynomial_residual)
~~~

算法适用于经过归一化、线性形中 x 的系数可化为 1 的表示，搜索实参数 b、c。输出项数是数值求解所得。要用 Catalecticant 矩阵的秩判定最短性，需要精确的分解等式，并核实项数等于严格的秩下界。

## 复现实验

先运行一个留出算例，检查安装和结果输出。

~~~sh
python examples/run_double_vandermonde_benchmark.py --benchmark correctness --global-seed 2027 --max-m 3 --max-n 3 --n-starts 8 --limit 1 --output-dir results/smoke
~~~

完整的运行设置、论文表格与记录的对应关系见 [实验复现说明](docs/REPRODUCE.md)。逐例记录位于 [data/experiments](data/experiments)，由合成算例产生。

| 目录 | 内容 |
| --- | --- |
| src/ternary_waring/double_vandermonde_sparse | 稀疏变量投影、参数个数搜索、逐项删减和算例生成 |
| src/ternary_waring | 多项式、Catalecticant 矩阵、代数对照方法及相关工具 |
| examples | 运行、对照、诊断和性能实验脚本 |
| tests | 自动测试 |
| benchmarks | 可复用的算例编号 |
| data/experiments | 第四节相关的结果、配置和汇总 |

## 引用

使用算法或实验结果时，请引用《三元齐次多项式 Waring 分解的稀疏变量投影算法》。

