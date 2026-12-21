# What is weak

- The live check is one month. October 2026 is the only forecast month published so far. A miss of 0.3% on one month says little. The simple method repeats last October, so the result also says October 2026 sales were close to October 2025.
- The first published figure can be revised. Statistics Canada revises months. The refresh check rejects a revision over 5%, but smaller ones will move the scores a little.
- The range is not a fresh test. The 5% is the 80th percentile of the backtest errors, and coverage is measured on those same 144 forecasts (76%, target 80%). Tested on 24 overlapping starting points, so the effective sample is much smaller than 144. A range built only from errors known at each starting point would have been wider, because the 2020 to 2022 errors were large.
- The simple method wins on a short, shocked history. There are 117 months, and 2020 to 2022 broke the usual pattern. That limits what the learned models can show. The Keras LSTM was within 0.4 points and was best in the April to July peak (2.9% against 3.3%), but that is one season.
- The Keras models were not tuned, and that is on purpose. Their settings were fixed before testing. A tuned version might score better, and I have not tested that.
- Provinces: reconciliation did not help. The simple method already adds up, so there was nothing to fix, and for Holt-Winters and gradient boosting the change was 0.2 points or less for Canada and Ontario. Ontario is harder than Canada (4.6% against 2.8% for the best method).
- "Rest of Canada" is a leftover. It holds Newfoundland and Labrador, Saskatchewan and the territories, because Statistics Canada hides many of their months. I cannot forecast those places one by one with this table.
- The API gives a range only for Canada, the one series the backtest measured.
- The monthly workflow has not run on GitHub yet. I ran its steps on my machine with the real table, but the schedule, the refit with TensorFlow on the runner and the pull request step are untested until the first run. The 25th is a guess at when the new month is out. If it is not, the run finds no new data and changes nothing.
- This is industry data, not Home Depot data. I do not know Home Depot's numbers.
