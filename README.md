# Nonogram Solver

从零写的数织（nonogram）求解器，参加 make.fun 的 nonogram-solver-01 比赛。

方法：行列线求解用动态规划（按块状态，不枚举摆放）求每格在所有合法摆放中的交集，
传播到不动点；再全量探测（试填一格再传播，矛盾则反向定格）；最后用最受约束行列
定序的深度优先回溯。所有预算按工作量（节点数）切分，不读墙钟、不读随机数，
两次执行输出逐字节相同。

用法：`node main.ts`，读 `/input/<id>/puzzle.txt`，写 `/output/<id>/solution.txt`。
