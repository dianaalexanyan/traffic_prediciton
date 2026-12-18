# Traffic prediction

A university project from 2023-2024: can you tell how heavy traffic will be from the day and hour?

The work is in [`Traffic_Prediction.ipynb`](Traffic_Prediction.ipynb). It explores 2,976 traffic counts taken every 15 minutes (cars, bikes, buses, trucks) and trains a decision tree to predict one of four levels: low, normal, high or heavy.

## Result

| | Accuracy on 596 test rows |
|---|---|
| Always answer "normal" | 54% |
| Decision tree | 76% |

The model is good at "normal" and "heavy" traffic, and weak at "low" and "high", which are rare in the data (it finds 29% and 17% of them).

**Limit of this result:** the hourly averages used as inputs were calculated before the data was split, so they include test rows. A fair test would calculate them from the training data only and test on later dates.

## Run it

```bash
pip install -r requirements.txt notebook
jupyter notebook Traffic_Prediction.ipynb
```

The notebook reads `Traffic.csv` from its own folder, so copy it there from `data/` first. The `src` and `tests` folders are an unfinished attempt to turn the notebook into a package, and some of those tests don't run.
