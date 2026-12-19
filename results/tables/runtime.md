| Stage                                                     | CSE-CIC-IDS2018   | CIC-IDS2017   |
|:----------------------------------------------------------|:------------------|:--------------|
| Data loading                                              | 5.5               | 1.7           |
| Source and service hierarchy                              | 8.1               | 2.1           |
| Encoder fit                                               | 42.4              | 17.3          |
| Encoder transform                                         | 56.4              | 18.8          |
| Forecast fit (all candidates)                             | 9.2               | 10.4          |
| Whitening fit                                             | 0.6               | 0.2           |
| Calibration                                               | 3.7               | 5.4           |
| Gated scoring of the test period, CrossPeer               | 7.7               | 22.1          |
| Gated scoring, other forecast-based rules (mean per rule) | 6.8               | 20.1          |
| Ungated scoring, all rules                                | 11.1              | 30.2          |
| Ablation variants (mean per variant)                      | 7.5               | 21.3          |
| Static Mahalanobis                                        | 0.4               | 0.2           |
| Isolation Forest                                          | 89.3              | 21.7          |
| k-NN distance                                             | 106.7             | 12.0          |
| Autoencoder (source)                                      | 14.4              | 4.1           |
| Metrics                                                   | 300.2             | 97.2          |
| Block bootstrap                                           | 243.3             | 29.3          |
| Group-size experiment                                     | 2290.8            | 2264.2        |
