# Arsenal Invincibles xG

An **Expected Goals (xG)** model trained on [StatsBomb Open Data](https://github.com/statsbomb/open-data)
and applied to Arsenal's unbeaten 2003-04 Premier League season ("The Invincibles").

> Work in progress: the full write-up (results, figures, methodology, limitations) lands at the end of the project.

## Project layout

```
.
├── src/xg/            # Python package: ingestion, features, models, plots
├── notebooks/         # Exploratory analysis
├── reports/figures/   # Figures used in this README
├── tests/             # pytest suite
└── data/              # Local data cache (git-ignored)
```

## Data

Data: StatsBomb Open Data.

## License

MIT, see [LICENSE](LICENSE).
