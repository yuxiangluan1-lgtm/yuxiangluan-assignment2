# BBF0104yuxiangluan Assignment 2: geostrophic transport, correlations, and trends

This report characterises RAPID 26°N transport time series and uses them to test geostrophic transport, persistence, trends, and lead-lag correlation. The analysis is reproducible with:

```bash
python assignment2_analysis.py
pytest -q
```

The scripts use AMOCatlas data on the standard `TIME` coordinate. The RAPID transport record used here is the 26°N MOC and `TRANS_UMO` series from `moc_transports.nc`; the Part 1 geostrophic estimate additionally uses the RAPID boundary hydrography in `ts_gridded.nc`.

## Part 1 - upper mid-ocean geostrophic transport

I estimated the upper mid-ocean geostrophic transport from the western and eastern RAPID boundary temperature and salinity profiles. Practical salinity and in-situ temperature were converted to TEOS-10 Absolute Salinity and Conservative Temperature, then dynamic height was calculated relative to a 4820 dbar reference level. The east-west dynamic-height difference gives zonally integrated geostrophic transport per unit depth through `(phi_east - phi_west) / f`. I then integrated from the surface to 1100 m, approximately the depth of the AMOC maximum.

This is intentionally not a full-depth integral. The assignment asks for the upper mid-ocean transport, which is the upper geostrophic contribution associated with the AMOC maximum. A full-depth integral would include the deep southward NADW/AABW layers and would answer a different question. The simple estimate is also not expected to be identical to RAPID's published `TRANS_UMO`, because the published product splits the interior at the Mid-Atlantic Ridge, uses detailed reference choices, and applies mass-balance adjustments.

![Part 1 overlay](figures/assignment2_part1_transport_overlay.png)

![Part 1 scatter](figures/assignment2_part1_scatter.png)

The overlay and scatter show that the hand-calculated geostrophic estimate tracks the official `TRANS_UMO` reasonably well. The correlation is `r = 0.77`, so the estimate captures much of the published variability. It is not identical: my estimate is about 5.0 Sv less negative on average than the published `TRANS_UMO`, and its standard deviation is larger (5.44 Sv versus 3.44 Sv). That offset and extra variance are consistent with the simplified method: this calculation uses one east-west dynamic-height difference and a fixed 1100 m integration depth, while the published product includes the Mid-Atlantic Ridge split and mass-balance adjustment.

## Part 2A - seasonal cycle, autocorrelation, and trend

For both MOC and `TRANS_UMO`, I calculated the monthly climatology and removed the seasonal cycle while keeping the overall mean. Keeping the mean makes the deseasonalised line easier to compare directly with the raw series: only the repeating annual signal is removed, not the level of the transport.

![MOC seasonal and trend analysis](figures/assignment2_part2a_moc_season_trend.png)

![TRANS_UMO seasonal and trend analysis](figures/assignment2_part2a_trans_umo_season_trend.png)

The autocorrelation plots show that neighbouring observations are not independent. I therefore used the integral decorrelation timescale to estimate an effective sample size and inflated the trend standard error by `sqrt(N / Neff)`. This is the honest test: a small raw p-value can become less convincing when the series is persistent. In the current run, MOC has a trend of -0.084 Sv yr^-1 with an effective standard error of 0.053 Sv yr^-1, so it is only 1.59 standard errors from zero and is not significant at 95% (`p = 0.114`). `TRANS_UMO` has a stronger negative trend of -0.147 Sv yr^-1 with an effective standard error of 0.048 Sv yr^-1; it is 3.05 standard errors from zero and is significant at 95% (`p = 0.003`). The effective sample sizes are much smaller than the raw number of monthly points, which is why this correction matters.

## Part 2B - cross-correlation and lead/lag

For the pair comparison, I used RAPID 26°N MOC and `TRANS_UMO`. They come from the same RAPID transport product and time grid, so the filtering mismatch problem is small compared with comparing two unrelated products. I resampled both to monthly means, removed the seasonal cycle from both, and then computed the normalised cross-correlation. My sign convention is: a negative lag means MOC leads `TRANS_UMO`; a positive lag means `TRANS_UMO` leads MOC.

![Cross-correlation](figures/assignment2_part2b_cross_correlation.png)

![Peak-lag scatter](figures/assignment2_part2b_peak_lag_scatter.png)

The raw and deseasonalised cross-correlations should not be interpreted in the same way. The raw series can share an annual cycle that raises correlation without proving dynamical coupling. The deseasonalised result is the more useful estimate for lead-lag behaviour. For MOC and `TRANS_UMO`, the peak deseasonalised correlation occurs at zero months, with `r = 0.38` (`r^2 = 0.15`). With the sign convention used here, this means there is no clear lead-lag separation: the two series vary most strongly together at the same monthly time step. Because the effective number of independent samples is far smaller than the raw monthly count, I interpret this as a moderate same-time relationship rather than a precise predictive lead.

## Part 3 - depth sensitivity

As an additional calculation, I repeated the Part 1 geostrophic estimate using three upper integration depths: 700 m, 1000 m, and 1100 m. This checks how strongly the result depends on the chosen AMOC-maximum depth.

![Depth sensitivity](figures/assignment2_part3_depth_sensitivity.png)

The sensitivity test is important because geostrophic transport is not a single automatic number. It depends on choices about the reference level, the integration depth, gap handling, and whether deep layers are included. In this run, integrating to 700 m gives a mean of -16.34 Sv and the strongest correlation with `TRANS_UMO` (`r = 0.80`), while 1000 m gives -14.07 Sv (`r = 0.78`) and 1100 m gives -13.41 Sv (`r = 0.77`). The 1100 m calculation is still the main result because it matches the assignment definition of integrating to the approximate AMOC maximum, but the sensitivity confirms that the exact depth choice matters.

## Reproducibility

The repository contains the implemented `correlation_trends` package, tests for the required functions, this report, and the script that regenerates the figures and numerical summary. The most important outputs are:

- `figures/assignment2_part1_transport_overlay.png`
- `figures/assignment2_part1_scatter.png`
- `figures/assignment2_part2a_moc_season_trend.png`
- `figures/assignment2_part2a_trans_umo_season_trend.png`
- `figures/assignment2_part2b_cross_correlation.png`
- `figures/assignment2_part2b_peak_lag_scatter.png`
- `figures/assignment2_part3_depth_sensitivity.png`
- `outputs/assignment2_summary.json`
