This directory contains benchmarks against existing MetaLearner
implementations from `econml` and `causalml`.

In order to recreate the benchmarks you can run the following:

```
$ git clone https://github.com/Quantco/metalearners.git
$ cd metalearners
$ pixi run -e benchmark postinstall
$ pixi run benchmark
```

After this, you can investigate `comparison.json`, e.g. by running

```
$ cat comparison.json
```

## Results

Recents results look as such, where each cell corresponds to an RMSE
on ground truth CATEs:

| T-learner                                                     | causalml_in_sample | causalml_oos | econml_in_sample | econml_oos | metalearners_in_sample | metalearners_oos |
| :------------------------------------------------------------ | -----------------: | -----------: | ---------------: | ---------: | ---------------------: | ---------------: |
| synthetic_data_continuous_outcome_binary_treatment_linear_te  |          0.0458966 |    0.0456347 |        0.0458966 |  0.0456347 |              0.0467864 |        0.0456347 |
| synthetic_data_binary_outcome_binary_treatment_linear_te      |          0.0213889 |    0.0216863 |              nan |        nan |              0.0216536 |        0.0216863 |
| twins_pandas                                                  |           0.308362 |     0.345602 |              nan |        nan |               0.354783 |         0.348551 |
| twins_numpy                                                   |           0.308362 |     0.345602 |              nan |        nan |               0.349543 |         0.345602 |
| synthetic_data_continuous_outcome_multi_treatment_linear_te   |          0.0615009 |     0.061717 |        0.0615009 |   0.061717 |              0.0621115 |         0.061717 |
| synthetic_data_continuous_outcome_multi_treatment_constant_te |           0.075331 |     0.075295 |         0.075331 |   0.075295 |              0.0759047 |         0.075295 |

| S-learner                                                     | causalml_in_sample | causalml_oos | econml_in_sample | econml_oos | metalearners_in_sample | metalearners_oos |
| :------------------------------------------------------------ | -----------------: | -----------: | ---------------: | ---------: | ---------------------: | ---------------: |
| synthetic_data_continuous_outcome_binary_treatment_linear_te  |            14.5706 |      14.6248 |          14.5706 |    14.6248 |                14.5707 |          14.6248 |
| synthetic_data_binary_outcome_binary_treatment_linear_te      |           0.229082 |     0.228602 |              nan |        nan |               0.229195 |         0.228601 |
| twins_pandas                                                  |           0.314253 |     0.318554 |              nan |        nan |               0.321511 |         0.318397 |
| twins_numpy                                                   |           0.314253 |     0.318554 |              nan |        nan |               0.321511 |         0.318397 |
| synthetic_data_continuous_outcome_multi_treatment_linear_te   |                nan |          nan |          14.1466 |    14.1853 |                 14.147 |          14.1853 |
| synthetic_data_continuous_outcome_multi_treatment_constant_te |                nan |          nan |       0.00897915 | 0.00897915 |              0.0101122 |       0.00897915 |

| X-learner                                                     | causalml_in_sample | causalml_oos | econml_in_sample | econml_oos | metalearners_in_sample | metalearners_oos |
| :------------------------------------------------------------ | -----------------: | -----------: | ---------------: | ---------: | ---------------------: | ---------------: |
| synthetic_data_continuous_outcome_binary_treatment_linear_te  |          0.0458966 |    0.0456347 |        0.0458966 |  0.0456347 |               0.046185 |        0.0456347 |
| synthetic_data_binary_outcome_binary_treatment_linear_te      |           0.304593 |     0.301885 |              nan |        nan |               0.304634 |         0.301834 |
| twins_pandas                                                  |           0.325027 |     0.335259 |              nan |        nan |               0.334088 |          0.33426 |
| twins_numpy                                                   |           0.325027 |     0.335259 |              nan |        nan |               0.330992 |         0.330445 |
| synthetic_data_continuous_outcome_multi_treatment_linear_te   |          0.0615009 |     0.061717 |        0.0615009 |   0.061717 |              0.0616481 |         0.061717 |
| synthetic_data_continuous_outcome_multi_treatment_constant_te |           0.075331 |     0.075295 |         0.075331 |   0.075295 |              0.0754751 |         0.075295 |

| R-learner                                                     | causalml_in_sample | causalml_oos | metalearners_in_sample | metalearners_oos |
| :------------------------------------------------------------ | -----------------: | -----------: | ---------------------: | ---------------: |
| synthetic_data_continuous_outcome_binary_treatment_linear_te  |          0.0463024 |    0.0471029 |               0.050259 |         0.047741 |
| synthetic_data_binary_outcome_binary_treatment_linear_te      |           0.304554 |     0.301834 |               0.304671 |         0.301833 |
| twins_pandas                                                  |           0.324892 |     0.352059 |               0.354841 |         0.352163 |
| twins_numpy                                                   |           0.327456 |      0.35651 |               0.349479 |         0.339678 |
| synthetic_data_continuous_outcome_multi_treatment_linear_te   |           0.278989 |     0.279377 |               0.287044 |         0.277529 |
| synthetic_data_continuous_outcome_multi_treatment_constant_te |          0.0814826 |    0.0815012 |              0.0848223 |        0.0809856 |

| DR-learner                                                    | causalml_in_sample | causalml_oos | econml_in_sample | econml_oos | metalearners_in_sample | metalearners_oos |
| :------------------------------------------------------------ | -----------------: | -----------: | ---------------: | ---------: | ---------------------: | ---------------: |
| synthetic_data_continuous_outcome_binary_treatment_linear_te  |           0.145998 |      0.22306 |         0.250178 |   0.254678 |              0.0477174 |        0.0452585 |
| synthetic_data_binary_outcome_binary_treatment_linear_te      |                nan |          nan |         0.304586 |   0.301867 |               0.304652 |         0.301817 |
| twins_pandas                                                  |                nan |          nan |              nan |        nan |               0.382051 |         0.371518 |
| twins_numpy                                                   |                nan |          nan |              nan |        nan |               0.367528 |         0.354263 |
| synthetic_data_continuous_outcome_multi_treatment_linear_te   |           0.461896 |     0.235731 |         0.353512 |   0.358389 |              0.0651785 |         0.062171 |
| synthetic_data_continuous_outcome_multi_treatment_constant_te |           0.297097 |     0.293274 |        0.0756767 |  0.0763008 |              0.0788395 |        0.0757611 |
