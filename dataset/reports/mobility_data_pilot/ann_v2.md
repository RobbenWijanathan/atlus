# Inbound benchmark specification

This release summarizes the design used for the [inbound matrix](ann_inbound_v2_plan.csv). This file participates in the campaign input digest. Its digest identifies this edition of the protocol. Historical run receipts retain their original identities.

Sample origin and destination pairs at direct distances from 3 km inclusive to 6 km exclusive. Constrain destinations to the central 1 km disk. Evaluate 1,000, 2,000, 3,000 and 4,000 requested trips. Keep offered journeys in the denominator when a request cannot enter or reach its destination.

## Infrastructure

Cross three binary choices, assigning each of the eight settings to each drawing. The three letters below identify a setting in order.

| Factor | First setting | Second setting |
|---|---|---|
| Junction control | P gives through corridors priority | S signals eligible major conflicts and retains priority elsewhere |
| Speed | F uses 40 km/h | H uses 50 km/h on through corridors and 30 elsewhere |
| Turn permissions | A permits all connected movements allowed by the drawing | R restricts reversals and tight two-link returns where a forward alternative exists |

Pair the sampled requests across policies. Uniform averaging over the eight settings defines a standardized policy mixture. It does not estimate the frequencies of these policies in real cities. Keep metro groups together across splits. Use high-load grouped RMSE for the main comparison. For inbound MAE, form the weighted mean across the four loads with relative weights 1, 2, 2, 1 before computing the error.

The [methods chapter](../../../docs/study.md) describes the utility and evaluation. The [results appendix](../../../results/tables.md) separates this benchmark from later scenarios using a fixed infrastructure policy.
