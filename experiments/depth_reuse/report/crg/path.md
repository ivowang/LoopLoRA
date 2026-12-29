# CRG · 原生训练 · 学习每个新任务后发生的变化

[本组汇总](README.md) · [每次切换对旧任务的变化](transitions.csv)

旧项变化为本阶段减上阶段，只计此前已学任务，正值为净提升。最小变化列保留符号。该阶段的新任务学习增量和旧项变化分别描述不同的任务集合。

## LoRA

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 5.47 | — | — | — | — | 5.47 |
| 2 | binary_alternation | 79.69 | +79.69 | -3.52 | base_conversion | -3.52 | 40.82 |
| 3 | binary_matrix | 99.61 | +99.61 | -20.90 | binary_alternation | -41.80 | 46.48 |
| 4 | caesar_cipher | 0.00 | +0.00 | -24.87 | binary_matrix | -66.80 | 16.21 |
| 5 | cryptarithm | 0.00 | +0.00 | +0.98 | binary_matrix | -9.38 | 13.75 |
| 6 | isomorphic_strings | 91.41 | +35.94 | -8.67 | binary_alternation | -23.05 | 19.47 |
| 7 | jugs | 31.25 | +31.25 | -2.28 | binary_alternation | -16.41 | 19.20 |
| 8 | rotate_matrix | 99.61 | +87.50 | -1.84 | jugs | -12.11 | 27.64 |
| 9 | string_manipulation | 54.69 | +48.44 | -10.30 | rotate_matrix | -56.64 | 21.48 |
| 10 | ab | 93.75 | +93.75 | -0.43 | rotate_matrix | -16.02 | 28.32 |

## InfLoRA 8

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 48.05 | +48.05 | +0.00 | base_conversion | +0.00 | 25.98 |
| 3 | binary_matrix | 99.61 | +99.61 | -0.20 | binary_alternation | -0.39 | 50.39 |
| 4 | caesar_cipher | 0.00 | +0.00 | -0.39 | base_conversion | -1.17 | 37.50 |
| 5 | cryptarithm | 0.39 | +0.39 | -0.20 | binary_alternation | -0.78 | 29.92 |
| 6 | isomorphic_strings | 85.55 | +80.47 | +0.08 | base_conversion | -0.39 | 39.26 |
| 7 | jugs | 31.64 | +31.64 | +0.07 | binary_alternation | -1.17 | 38.23 |
| 8 | rotate_matrix | 99.22 | +96.09 | +0.06 | base_conversion | -0.39 | 45.90 |
| 9 | string_manipulation | 46.88 | +45.31 | -0.20 | jugs | -1.56 | 45.83 |
| 10 | ab | 94.92 | +94.92 | +0.22 | base_conversion | -0.39 | 50.94 |

## InfLoRA 10

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 5.08 | — | — | — | — | 5.08 |
| 2 | binary_alternation | 72.66 | +72.66 | +0.39 | base_conversion | +0.39 | 39.06 |
| 3 | binary_matrix | 99.22 | +99.22 | +1.95 | base_conversion | +0.39 | 60.42 |
| 4 | caesar_cipher | 0.00 | +0.00 | +0.39 | base_conversion | -0.39 | 45.61 |
| 5 | cryptarithm | 0.00 | +0.00 | -0.29 | base_conversion | -0.39 | 36.25 |
| 6 | isomorphic_strings | 86.72 | +32.42 | -0.23 | binary_alternation | -1.56 | 44.47 |
| 7 | jugs | 30.86 | +30.86 | -0.26 | binary_alternation | -1.17 | 42.30 |
| 8 | rotate_matrix | 99.61 | +97.27 | -0.33 | jugs | -1.56 | 49.17 |
| 9 | string_manipulation | 46.09 | +44.92 | -0.24 | binary_alternation | -1.56 | 48.61 |
| 10 | ab | 99.22 | +99.22 | -0.09 | binary_alternation | -0.39 | 53.59 |

## 共享方向

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 93.36 | +93.36 | -2.73 | base_conversion | -2.73 | 47.27 |
| 3 | binary_matrix | 98.83 | +98.83 | -10.55 | binary_alternation | -20.70 | 57.42 |
| 4 | caesar_cipher | 0.00 | +0.00 | -7.81 | binary_alternation | -23.44 | 37.21 |
| 5 | cryptarithm | 0.00 | +0.00 | +0.20 | binary_matrix | -3.91 | 29.92 |
| 6 | isomorphic_strings | 85.16 | +85.16 | -4.14 | binary_alternation | -19.14 | 35.68 |
| 7 | jugs | 31.64 | +31.64 | -0.98 | binary_alternation | -4.30 | 34.26 |
| 8 | rotate_matrix | 98.83 | +97.27 | -12.28 | binary_matrix | -84.38 | 31.59 |
| 9 | string_manipulation | 44.92 | +40.62 | +0.59 | jugs | -1.56 | 33.59 |
| 10 | ab | 96.09 | +96.09 | +0.91 | rotate_matrix | -2.34 | 40.66 |

## 合并二阶矩

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 63.67 | +63.67 | -3.12 | base_conversion | -3.12 | 32.23 |
| 3 | binary_matrix | 99.61 | +99.61 | +1.37 | base_conversion | +0.78 | 55.60 |
| 4 | caesar_cipher | 0.00 | +0.00 | -6.38 | binary_alternation | -16.80 | 36.91 |
| 5 | cryptarithm | 0.00 | +0.00 | +1.17 | base_conversion | +0.00 | 30.47 |
| 6 | isomorphic_strings | 88.28 | +88.28 | -1.41 | binary_matrix | -5.08 | 38.93 |
| 7 | jugs | 35.16 | +35.16 | +0.00 | binary_alternation | -2.73 | 38.39 |
| 8 | rotate_matrix | 98.83 | +93.75 | -8.04 | binary_matrix | -58.20 | 38.92 |
| 9 | string_manipulation | 48.83 | +46.09 | -1.27 | binary_matrix | -5.86 | 38.89 |
| 10 | ab | 92.97 | +92.97 | -0.74 | binary_matrix | -3.52 | 43.63 |

## 逐轮复用

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 79.69 | +79.69 | -2.73 | base_conversion | -2.73 | 40.43 |
| 3 | binary_matrix | 98.83 | +98.83 | -2.54 | binary_alternation | -4.69 | 58.20 |
| 4 | caesar_cipher | 0.00 | +0.00 | -3.52 | binary_alternation | -10.16 | 41.02 |
| 5 | cryptarithm | 0.39 | +0.39 | +1.56 | binary_matrix | +0.00 | 34.14 |
| 6 | isomorphic_strings | 84.77 | +84.77 | -2.73 | binary_alternation | -12.11 | 40.30 |
| 7 | jugs | 36.33 | +36.33 | -1.04 | binary_alternation | -5.08 | 38.84 |
| 8 | rotate_matrix | 99.22 | +91.41 | -8.26 | binary_matrix | -49.61 | 39.16 |
| 9 | string_manipulation | 51.56 | +51.56 | +0.73 | jugs | -1.95 | 41.19 |
| 10 | ab | 97.66 | +97.66 | -0.43 | binary_matrix | -3.12 | 46.45 |

## Multi-depth Fisher 8

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 8.59 | — | — | — | — | 8.59 |
| 2 | binary_alternation | 80.86 | +73.44 | +0.00 | base_conversion | +0.00 | 44.73 |
| 3 | binary_matrix | 99.61 | +99.61 | -1.17 | binary_alternation | -1.56 | 62.24 |
| 4 | caesar_cipher | 0.00 | +0.00 | -0.39 | binary_alternation | -1.56 | 46.39 |
| 5 | cryptarithm | 0.00 | +0.00 | -0.78 | base_conversion | -1.95 | 36.48 |
| 6 | isomorphic_strings | 90.62 | +40.23 | +0.08 | binary_alternation | -0.39 | 45.57 |
| 7 | jugs | 29.30 | +28.12 | +0.13 | isomorphic_strings | -0.78 | 43.36 |
| 8 | rotate_matrix | 100.00 | +78.91 | +0.06 | binary_alternation | -0.78 | 50.49 |
| 9 | string_manipulation | 49.61 | +47.27 | -0.73 | isomorphic_strings | -2.73 | 49.74 |
| 10 | ab | 97.66 | +97.66 | -0.35 | binary_alternation | -1.95 | 54.22 |

## 历史 InfLoRA 8

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 75.78 | +62.89 | +0.39 | base_conversion | +0.39 | 40.04 |
| 3 | binary_matrix | 100.00 | +100.00 | +0.39 | base_conversion | -0.39 | 60.29 |
| 4 | caesar_cipher | 0.00 | +0.00 | -0.26 | binary_alternation | -1.56 | 45.02 |
| 5 | cryptarithm | 0.39 | +0.39 | -0.20 | base_conversion | -0.78 | 35.94 |
| 6 | isomorphic_strings | 90.62 | +72.66 | +0.00 | base_conversion | -0.39 | 45.05 |
| 7 | jugs | 37.89 | +37.11 | +0.20 | isomorphic_strings | -0.39 | 44.20 |
| 8 | rotate_matrix | 99.22 | +95.70 | +0.22 | binary_matrix | -0.39 | 51.27 |
| 9 | string_manipulation | 48.44 | +48.44 | -0.05 | base_conversion | -0.39 | 50.91 |
| 10 | ab | 95.70 | +95.70 | -0.52 | string_manipulation | -1.56 | 54.92 |

## InfLoRA 8 + 历史响应正则

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 56.25 | +56.25 | +0.00 | base_conversion | +0.00 | 30.08 |
| 3 | binary_matrix | 99.61 | +99.61 | +1.17 | base_conversion | +1.17 | 54.04 |
| 4 | caesar_cipher | 0.00 | +0.00 | -0.26 | base_conversion | -0.78 | 40.33 |
| 5 | cryptarithm | 0.00 | +0.00 | +0.10 | base_conversion | -0.39 | 32.34 |
| 6 | isomorphic_strings | 85.55 | +85.55 | -0.62 | binary_alternation | -2.73 | 40.69 |
| 7 | jugs | 33.98 | +33.98 | +0.20 | binary_matrix | +0.00 | 39.90 |
| 8 | rotate_matrix | 98.83 | +93.75 | +0.28 | binary_matrix | +0.00 | 47.51 |
| 9 | string_manipulation | 46.48 | +44.92 | +0.05 | isomorphic_strings | -1.17 | 47.44 |
| 10 | ab | 97.27 | +97.27 | -0.22 | base_conversion | -0.39 | 52.23 |

## 逐步约束复用

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 46.48 | +46.48 | -0.78 | base_conversion | -0.78 | 24.80 |
| 3 | binary_matrix | 98.05 | +98.05 | +0.59 | base_conversion | +0.39 | 49.61 |
| 4 | caesar_cipher | 0.00 | +0.00 | -1.69 | binary_alternation | -3.91 | 35.94 |
| 5 | cryptarithm | 0.00 | +0.00 | -0.29 | binary_alternation | -1.17 | 28.52 |
| 6 | isomorphic_strings | 89.06 | +89.06 | -0.55 | binary_alternation | -2.73 | 38.15 |
| 7 | jugs | 30.47 | +30.47 | -0.72 | binary_alternation | -3.12 | 36.44 |
| 8 | rotate_matrix | 99.61 | +97.66 | -0.45 | base_conversion | -1.17 | 43.95 |
| 9 | string_manipulation | 50.39 | +41.41 | -0.29 | jugs | -3.52 | 44.40 |
| 10 | ab | 96.09 | +96.09 | -0.13 | binary_matrix | -1.95 | 49.45 |

## 补空间逐轮增量

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 63.28 | +63.28 | -0.39 | base_conversion | -0.39 | 33.40 |
| 3 | binary_matrix | 98.05 | +98.05 | -1.56 | binary_alternation | -3.91 | 53.91 |
| 4 | caesar_cipher | 0.00 | +0.00 | +0.78 | binary_matrix | +0.39 | 41.02 |
| 5 | cryptarithm | 0.00 | +0.00 | +0.68 | base_conversion | -0.78 | 33.36 |
| 6 | isomorphic_strings | 87.11 | +87.11 | +0.16 | binary_alternation | +0.00 | 42.45 |
| 7 | jugs | 32.81 | +32.81 | -0.91 | binary_alternation | -2.73 | 40.29 |
| 8 | rotate_matrix | 100.00 | +90.23 | -2.73 | binary_alternation | -8.98 | 45.36 |
| 9 | string_manipulation | 44.53 | +42.58 | -0.88 | binary_alternation | -6.25 | 44.49 |
| 10 | ab | 99.61 | +99.61 | +0.17 | isomorphic_strings | -1.95 | 50.16 |

## 仅末轮额外分支

| 阶段 | 训练项 | 刚学完 | 学习增量 | 旧项变化 | 变化最小的旧项 | 最小变化 | 已见均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | base_conversion | 3.91 | — | — | — | — | 3.91 |
| 2 | binary_alternation | 65.62 | +65.62 | -0.78 | base_conversion | -0.78 | 34.38 |
| 3 | binary_matrix | 98.83 | +98.83 | +1.37 | base_conversion | -0.39 | 56.77 |
| 4 | caesar_cipher | 0.00 | +0.00 | -0.39 | binary_alternation | -1.95 | 42.29 |
| 5 | cryptarithm | 0.00 | +0.00 | -1.07 | binary_alternation | -3.91 | 32.97 |
| 6 | isomorphic_strings | 89.06 | +89.06 | -0.16 | binary_alternation | -0.78 | 42.19 |
| 7 | jugs | 28.52 | +28.52 | -0.39 | isomorphic_strings | -1.17 | 39.90 |
| 8 | rotate_matrix | 99.61 | +94.92 | -0.61 | binary_alternation | -3.52 | 46.83 |
| 9 | string_manipulation | 46.88 | +46.88 | -0.83 | binary_alternation | -2.73 | 46.09 |
| 10 | ab | 83.98 | +83.98 | +0.04 | jugs | -1.17 | 49.92 |
