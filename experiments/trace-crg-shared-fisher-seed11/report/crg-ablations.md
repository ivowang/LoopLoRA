# CRG Algorithmic stage-by-task scores

CRG 使用原生末轮监督。[末轮监督基线总表](../../trace-native-ce-seed11/report/comparison.md)

Ouro-1.4B at inference depth 4, seed 11. Cells show exact pass@1 as percentages.

The shared frozen Ouro scores at stage 0 are base_conversion 0.00, binary_alternation 0.00, binary_matrix 0.00, caesar_cipher 0.00, cryptarithm 0.00, isomorphic_strings 0.00, jugs 0.00, rotate_matrix 0.00, string_manipulation 0.00, ab 0.00.

## Multi-depth Fisher (rank 8, Fisher 2/3/4)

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

## No Fisher

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.00 | 6.25 | 0.25 | 0.00 | 0.00 | 45.00 | 0.00 | 2.00 | 19.50 | 0.25 |
| 2 · binary_alternation | 4.00 | 43.00 | 0.25 | 0.00 | 0.00 | 48.25 | 0.00 | 5.00 | 5.25 | 0.25 |
| 3 · binary_matrix | 4.25 | 38.75 | 96.75 | 0.00 | 0.25 | 49.25 | 0.00 | 18.00 | 1.25 | 0.00 |
| 4 · caesar_cipher | 2.75 | 22.50 | 65.25 | 0.00 | 0.00 | 48.00 | 0.25 | 11.25 | 0.25 | 0.00 |
| 5 · cryptarithm | 2.50 | 6.50 | 30.25 | 0.00 | 0.00 | 54.25 | 0.00 | 9.50 | 0.00 | 0.00 |
| 6 · isomorphic_strings | 3.00 | 33.50 | 34.00 | 0.00 | 0.00 | 88.75 | 0.25 | 11.00 | 0.25 | 0.00 |
| 7 · jugs | 3.00 | 33.25 | 43.50 | 0.00 | 0.00 | 89.00 | 15.00 | 11.00 | 0.00 | 0.00 |
| 8 · rotate_matrix | 2.25 | 31.25 | 25.25 | 0.00 | 0.00 | 87.25 | 16.00 | 98.25 | 3.00 | 0.00 |
| 9 · string_manipulation | 2.75 | 1.00 | 16.25 | 0.00 | 0.00 | 71.75 | 9.00 | 73.75 | 48.25 | 0.75 |
| 10 · ab | 2.25 | 1.50 | 16.75 | 0.00 | 0.00 | 74.50 | 6.75 | 70.25 | 49.25 | 70.50 |

## Final Fisher

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 4.75 | 6.50 | 0.50 | 0.00 | 0.00 | 44.25 | 0.00 | 1.75 | 19.50 | 0.25 |
| 2 · binary_alternation | 4.75 | 38.25 | 1.50 | 0.00 | 0.00 | 49.25 | 0.00 | 2.00 | 18.25 | 0.50 |
| 3 · binary_matrix | 4.75 | 38.25 | 94.75 | 0.00 | 0.00 | 49.25 | 0.00 | 22.25 | 15.25 | 0.00 |
| 4 · caesar_cipher | 4.75 | 37.25 | 93.75 | 0.00 | 0.00 | 49.25 | 0.25 | 19.75 | 9.00 | 0.00 |
| 5 · cryptarithm | 4.00 | 38.00 | 93.25 | 0.00 | 0.00 | 49.25 | 0.00 | 18.50 | 6.25 | 0.00 |
| 6 · isomorphic_strings | 4.25 | 35.00 | 93.00 | 0.00 | 0.00 | 90.75 | 0.25 | 19.00 | 6.75 | 0.00 |
| 7 · jugs | 4.00 | 36.00 | 93.00 | 0.00 | 0.00 | 91.25 | 16.25 | 19.25 | 7.75 | 0.00 |
| 8 · rotate_matrix | 4.25 | 35.25 | 88.25 | 0.00 | 0.00 | 91.50 | 16.75 | 98.25 | 7.00 | 0.25 |
| 9 · string_manipulation | 4.75 | 36.25 | 88.50 | 0.00 | 0.00 | 89.25 | 16.75 | 98.00 | 51.25 | 0.50 |
| 10 · ab | 4.00 | 37.25 | 86.25 | 0.00 | 0.00 | 89.75 | 16.75 | 97.50 | 51.25 | 64.50 |

## Fisher 2/4

| Stage · trained task | base_conversion | binary_alternation | binary_matrix | caesar_cipher | cryptarithm | isomorphic_strings | jugs | rotate_matrix | string_manipulation | ab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · base_conversion | 5.00 | 6.50 | 0.25 | 0.00 | 0.00 | 44.50 | 0.00 | 2.25 | 19.75 | 0.50 |
| 2 · binary_alternation | 4.75 | 42.50 | 1.50 | 0.00 | 0.00 | 49.25 | 0.00 | 1.50 | 18.75 | 0.25 |
| 3 · binary_matrix | 5.25 | 44.50 | 96.00 | 0.00 | 0.00 | 49.25 | 0.00 | 19.75 | 14.75 | 0.00 |
| 4 · caesar_cipher | 4.25 | 42.25 | 95.75 | 0.00 | 0.25 | 49.25 | 0.00 | 18.00 | 9.25 | 0.25 |
| 5 · cryptarithm | 4.50 | 44.00 | 96.00 | 0.00 | 0.00 | 49.25 | 0.00 | 19.25 | 6.75 | 0.25 |
| 6 · isomorphic_strings | 4.00 | 42.50 | 96.00 | 0.00 | 0.00 | 88.50 | 0.00 | 20.50 | 8.25 | 0.00 |
| 7 · jugs | 4.25 | 42.75 | 96.50 | 0.00 | 0.00 | 87.75 | 16.25 | 21.00 | 8.25 | 0.50 |
| 8 · rotate_matrix | 4.00 | 42.75 | 94.75 | 0.00 | 0.00 | 88.00 | 17.00 | 98.75 | 7.75 | 0.50 |
| 9 · string_manipulation | 4.50 | 43.25 | 94.75 | 0.00 | 0.00 | 89.25 | 16.00 | 98.75 | 51.75 | 0.50 |
| 10 · ab | 4.25 | 44.25 | 94.00 | 0.00 | 0.00 | 89.50 | 16.25 | 98.75 | 52.75 | 89.75 |
