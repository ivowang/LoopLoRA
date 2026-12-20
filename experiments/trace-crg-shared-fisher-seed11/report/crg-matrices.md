# CRG Algorithmic stage-by-task scores

CRG 使用原生末轮监督。[末轮监督基线总表](../../trace-native-ce-seed11/report/comparison.md)

Ouro-1.4B at inference depth 4, seed 11. Cells show exact pass@1 as percentages.

The shared frozen Ouro scores at stage 0 are base_conversion 0.00, binary_alternation 0.00, binary_matrix 0.00, caesar_cipher 0.00, cryptarithm 0.00, isomorphic_strings 0.00, jugs 0.00, rotate_matrix 0.00, string_manipulation 0.00, ab 0.00.

## LoRA

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.00 | 7.00 | 0.25 | 0.00 | 0.00 | 44.00 | 0.00 | 2.00 | 19.25 | 0.75 |
| 2 · binary_alternation | 4.50 | 42.00 | 0.25 | 0.00 | 0.00 | 49.25 | 0.50 | 0.00 | 12.00 | 0.00 |
| 3 · binary_matrix | 3.50 | 36.50 | 98.00 | 0.00 | 0.00 | 49.25 | 0.00 | 20.50 | 0.25 | 0.00 |
| 4 · caesar_cipher | 1.75 | 40.25 | 34.00 | 0.00 | 0.00 | 49.25 | 0.00 | 17.50 | 0.25 | 0.00 |
| 5 · cryptarithm | 2.25 | 19.00 | 17.00 | 0.00 | 0.00 | 49.25 | 0.00 | 4.25 | 0.25 | 0.00 |
| 6 · isomorphic_strings | 1.25 | 33.50 | 21.75 | 0.00 | 0.00 | 90.00 | 0.00 | 4.25 | 0.00 | 0.00 |
| 7 · jugs | 1.50 | 23.25 | 13.75 | 0.00 | 0.00 | 86.50 | 16.50 | 2.75 | 1.00 | 0.00 |
| 8 · rotate_matrix | 2.75 | 14.75 | 24.00 | 0.00 | 0.00 | 84.75 | 15.50 | 98.50 | 1.00 | 0.00 |
| 9 · string_manipulation | 4.25 | 12.50 | 14.00 | 0.00 | 0.00 | 71.00 | 9.50 | 71.50 | 50.75 | 0.75 |
| 10 · ab | 3.00 | 18.00 | 11.50 | 0.00 | 0.00 | 68.00 | 7.50 | 56.50 | 49.00 | 54.25 |

## O-LoRA

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.50 | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.25 | 4.00 | 0.00 |
| 2 · binary_alternation | 4.75 | 35.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.00 | 0.00 |
| 3 · binary_matrix | 4.25 | 20.25 | 94.75 | 0.00 | 0.00 | 0.00 | 0.00 | 24.50 | 0.25 | 0.00 |
| 4 · caesar_cipher | 2.75 | 14.25 | 0.00 | 0.00 | 0.00 | 0.75 | 0.00 | 6.00 | 1.25 | 0.25 |
| 5 · cryptarithm | 2.00 | 8.50 | 4.50 | 0.00 | 0.00 | 48.25 | 0.00 | 1.75 | 2.75 | 0.00 |
| 6 · isomorphic_strings | 2.00 | 7.50 | 4.50 | 0.00 | 0.00 | 88.25 | 0.00 | 3.00 | 0.75 | 0.00 |
| 7 · jugs | 2.00 | 17.25 | 10.25 | 0.00 | 0.00 | 89.00 | 15.50 | 2.75 | 1.00 | 0.00 |
| 8 · rotate_matrix | 2.25 | 20.00 | 10.00 | 0.00 | 0.00 | 75.25 | 10.00 | 97.25 | 8.50 | 0.00 |
| 9 · string_manipulation | 2.50 | 11.50 | 8.50 | 0.00 | 0.00 | 53.25 | 8.75 | 54.50 | 47.25 | 0.75 |
| 10 · ab | 1.75 | 4.00 | 5.50 | 0.00 | 0.00 | 56.50 | 3.50 | 45.50 | 48.00 | 78.25 |

## SD-LoRA

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 3.50 | 0.00 | 2.25 | 0.00 | 0.00 | 0.00 | 0.00 | 1.75 | 19.50 | 0.00 |
| 2 · binary_alternation | 3.75 | 30.25 | 0.00 | 0.00 | 0.00 | 4.25 | 0.00 | 6.25 | 12.25 | 0.00 |
| 3 · binary_matrix | 3.50 | 25.25 | 84.50 | 0.00 | 0.00 | 0.50 | 0.00 | 27.75 | 5.75 | 0.25 |
| 4 · caesar_cipher | 2.75 | 25.00 | 25.25 | 0.00 | 0.00 | 46.25 | 0.00 | 24.00 | 0.50 | 0.00 |
| 5 · cryptarithm | 2.75 | 18.75 | 1.00 | 0.00 | 0.00 | 49.25 | 0.25 | 2.00 | 1.50 | 0.00 |
| 6 · isomorphic_strings | 2.75 | 25.00 | 10.00 | 0.00 | 0.00 | 82.00 | 0.00 | 3.75 | 2.25 | 0.00 |
| 7 · jugs | 3.25 | 25.75 | 7.75 | 0.00 | 0.00 | 84.50 | 15.00 | 9.00 | 3.25 | 0.25 |
| 8 · rotate_matrix | 2.75 | 14.00 | 7.00 | 0.00 | 0.00 | 71.00 | 8.50 | 97.75 | 3.50 | 0.00 |
| 9 · string_manipulation | 3.00 | 1.75 | 9.25 | 0.00 | 0.00 | 71.25 | 6.00 | 77.50 | 49.25 | 1.00 |
| 10 · ab | 3.50 | 10.50 | 10.00 | 0.00 | 0.00 | 68.25 | 11.25 | 51.50 | 47.50 | 33.00 |

## InfLoRA

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 3.75 | 3.25 | 0.00 | 0.00 | 0.00 | 49.25 | 0.00 | 2.25 | 1.25 | 0.25 |
| 2 · binary_alternation | 3.75 | 32.50 | 0.00 | 0.00 | 0.00 | 48.75 | 0.00 | 5.75 | 6.50 | 1.00 |
| 3 · binary_matrix | 4.25 | 31.25 | 98.25 | 0.00 | 0.00 | 49.00 | 0.00 | 17.25 | 7.00 | 0.00 |
| 4 · caesar_cipher | 4.00 | 31.00 | 98.00 | 0.00 | 0.25 | 48.00 | 0.00 | 16.75 | 7.25 | 0.25 |
| 5 · cryptarithm | 3.75 | 32.25 | 98.00 | 0.00 | 0.00 | 48.25 | 0.00 | 17.25 | 6.75 | 0.00 |
| 6 · isomorphic_strings | 3.75 | 33.00 | 98.00 | 0.00 | 0.00 | 90.75 | 0.00 | 18.25 | 6.50 | 0.25 |
| 7 · jugs | 3.50 | 32.50 | 98.25 | 0.00 | 0.00 | 90.75 | 16.50 | 19.75 | 8.00 | 0.25 |
| 8 · rotate_matrix | 3.75 | 32.75 | 97.50 | 0.00 | 0.00 | 90.75 | 16.00 | 98.25 | 7.50 | 0.25 |
| 9 · string_manipulation | 4.00 | 31.00 | 97.75 | 0.00 | 0.00 | 90.75 | 15.75 | 98.00 | 47.50 | 0.50 |
| 10 · ab | 3.25 | 31.50 | 97.50 | 0.00 | 0.00 | 91.25 | 15.75 | 97.75 | 47.25 | 51.75 |

## HiDe-Prompt

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 · binary_alternation | 0.00 | 34.50 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 · binary_matrix | 0.00 | 31.00 | 48.75 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 · caesar_cipher | 0.00 | 34.00 | 48.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 · cryptarithm | 0.00 | 34.75 | 46.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 6 · isomorphic_strings | 0.00 | 28.50 | 46.50 | 0.00 | 0.00 | 55.75 | 0.00 | 0.00 | 0.00 | 0.00 |
| 7 · jugs | 0.00 | 34.75 | 49.50 | 0.00 | 0.00 | 57.50 | 5.25 | 0.00 | 0.00 | 0.00 |
| 8 · rotate_matrix | 0.00 | 36.25 | 46.75 | 0.00 | 0.00 | 55.25 | 3.00 | 71.75 | 0.00 | 0.00 |
| 9 · string_manipulation | 0.00 | 34.75 | 44.25 | 0.00 | 0.00 | 51.25 | 2.25 | 74.25 | 30.75 | 0.00 |
| 10 · ab | 0.00 | 35.00 | 42.25 | 0.00 | 0.00 | 54.75 | 1.50 | 73.25 | 31.25 | 21.50 |

## CODA-Prompt

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 · binary_alternation | 0.00 | 31.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 · binary_matrix | 0.25 | 0.00 | 43.25 | 0.00 | 0.00 | 0.00 | 0.00 | 20.00 | 0.25 | 0.00 |
| 4 · caesar_cipher | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.50 | 0.00 | 0.00 | 2.25 | 0.00 |
| 5 · cryptarithm | 0.00 | 9.25 | 3.25 | 0.00 | 0.00 | 50.75 | 0.00 | 3.50 | 0.75 | 0.00 |
| 6 · isomorphic_strings | 0.50 | 5.75 | 2.25 | 0.00 | 0.00 | 72.75 | 0.00 | 8.00 | 5.75 | 0.00 |
| 7 · jugs | 0.75 | 13.00 | 2.25 | 0.00 | 0.00 | 61.00 | 10.50 | 12.00 | 2.50 | 0.00 |
| 8 · rotate_matrix | 0.50 | 11.00 | 2.25 | 0.00 | 0.00 | 65.00 | 0.00 | 81.00 | 4.25 | 0.00 |
| 9 · string_manipulation | 0.75 | 0.25 | 2.75 | 0.00 | 0.00 | 28.75 | 0.00 | 31.00 | 17.75 | 0.75 |
| 10 · ab | 0.25 | 1.75 | 2.25 | 0.00 | 0.00 | 55.00 | 0.00 | 15.25 | 11.75 | 15.50 |

## Multi-depth Fisher (rank 8)

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.00 | 6.25 | 0.25 | 0.00 | 0.00 | 45.00 | 0.00 | 2.00 | 19.50 | 0.25 |
| 2 · binary_alternation | 4.75 | 45.50 | 1.50 | 0.00 | 0.00 | 49.25 | 0.00 | 1.75 | 20.75 | 0.25 |
| 3 · binary_matrix | 5.25 | 45.00 | 94.00 | 0.00 | 0.00 | 49.25 | 0.00 | 23.25 | 15.75 | 0.00 |
| 4 · caesar_cipher | 4.50 | 44.25 | 92.50 | 0.00 | 0.00 | 49.25 | 0.00 | 20.50 | 12.00 | 0.25 |
| 5 · cryptarithm | 4.25 | 44.25 | 94.50 | 0.00 | 0.00 | 49.25 | 0.00 | 21.00 | 7.75 | 0.25 |
| 6 · isomorphic_strings | 4.25 | 41.75 | 94.00 | 0.00 | 0.00 | 88.50 | 0.00 | 23.00 | 8.00 | 0.00 |
| 7 · jugs | 4.00 | 43.25 | 92.75 | 0.00 | 0.00 | 87.75 | 15.25 | 22.75 | 8.25 | 0.00 |
| 8 · rotate_matrix | 4.50 | 42.50 | 91.25 | 0.00 | 0.00 | 88.00 | 15.00 | 97.00 | 8.00 | 0.25 |
| 9 · string_manipulation | 4.00 | 44.75 | 92.75 | 0.00 | 0.00 | 88.50 | 16.00 | 96.50 | 50.00 | 0.50 |
| 10 · ab | 3.75 | 46.75 | 91.25 | 0.00 | 0.00 | 88.75 | 17.00 | 96.50 | 51.75 | 87.25 |

## Multi-depth Fisher (rank 32)

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.75 | 1.75 | 0.75 | 0.00 | 0.00 | 46.25 | 0.00 | 1.00 | 3.50 | 0.00 |
| 2 · binary_alternation | 5.00 | 45.25 | 0.75 | 0.00 | 0.00 | 50.25 | 0.00 | 2.25 | 1.25 | 0.25 |
| 3 · binary_matrix | 5.50 | 46.00 | 98.25 | 0.00 | 0.25 | 50.25 | 0.00 | 27.75 | 1.25 | 0.00 |
| 4 · caesar_cipher | 5.25 | 45.50 | 98.50 | 0.00 | 0.00 | 49.25 | 0.00 | 27.50 | 0.25 | 0.00 |
| 5 · cryptarithm | 5.75 | 44.50 | 98.75 | 0.00 | 0.00 | 50.25 | 2.75 | 27.75 | 0.25 | 0.00 |
| 6 · isomorphic_strings | 5.50 | 44.25 | 98.50 | 0.00 | 0.00 | 90.75 | 2.75 | 28.25 | 0.25 | 0.00 |
| 7 · jugs | 5.00 | 43.25 | 98.25 | 0.00 | 0.00 | 91.25 | 15.25 | 28.25 | 0.25 | 0.25 |
| 8 · rotate_matrix | 4.50 | 45.00 | 97.25 | 0.00 | 0.00 | 91.00 | 15.50 | 98.50 | 0.25 | 0.00 |
| 9 · string_manipulation | 4.75 | 46.00 | 95.00 | 0.00 | 0.00 | 90.75 | 15.00 | 97.50 | 53.25 | 0.25 |
| 10 · ab | 5.50 | 45.50 | 96.50 | 0.00 | 0.00 | 90.75 | 15.00 | 97.50 | 53.75 | 95.50 |
