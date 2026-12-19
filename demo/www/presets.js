// Example data sets: the CSV file, the model to fit and where the data come from.
export const PRESETS = [
  {
    id: "longley",
    title: "Longley (1967): US employment, OLS",
    file: "data/longley.csv",
    spec: { model: "ols", formula: "TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR" },
    about:
      "Total employment against six economic series, 1947-1962. A classic test of " +
      "numerical accuracy: the regressors are nearly collinear.",
    source:
      "J. W. Longley (1967), Journal of the American Statistical Association 62, 819-841. " +
      "Public domain, as distributed with statsmodels.",
  },
  {
    id: "dobson",
    title: "Dobson (1990): trial counts, Poisson GLM",
    file: "data/dobson.csv",
    spec: { model: "glm", formula: "counts ~ C(outcome) + C(treatment)", family: "poisson", link: null },
    about:
      "Counts from a randomized controlled trial with three treatments and three outcomes. " +
      "C() turns the integer columns into categories.",
    source:
      "A. J. Dobson (1990), An Introduction to Generalized Linear Models, p. 93; " +
      "the first example of glm() in R.",
  },
  {
    id: "clotting",
    title: "McCullagh and Nelder (1989): clotting times, Gamma GLM",
    file: "data/clotting.csv",
    spec: { model: "glm", formula: "lot1 ~ np.log(u)", family: "gamma", link: null },
    about:
      "Blood clotting time in seconds (lot1, lot2: two lots of the clotting agent) against " +
      "the plasma concentration u in percent.",
    source:
      "P. McCullagh and J. A. Nelder (1989), Generalized Linear Models, 2nd ed., pp. 300-302; " +
      "also an example of glm() in R.",
  },
  {
    id: "challenger",
    title: "Challenger O-rings (1986): logit",
    file: "data/challenger.csv",
    spec: { model: "logit", formula: "any_distress ~ temp" },
    about:
      "Thermal distress (erosion or blowby) of a field-joint O-ring against the launch " +
      "temperature in °F, for the 23 Space Shuttle flights before the Challenger accident. " +
      "distress counts the affected O-rings out of six; any_distress is 1 if there was any.",
    source:
      "D. Draper (1993), Challenger USA Space Shuttle O-Ring [Dataset], UCI Machine Learning " +
      "Repository, CC BY 4.0 (converted to CSV, any_distress added). Analysed by S. R. Dalal, " +
      "E. B. Fowlkes and B. Hoadley (1989), JASA 84, 945-957.",
    url: "https://doi.org/10.24432/C5PW2T",
  },
  {
    id: "inflation",
    title: "US inflation 1959-2009: ARIMA(1, 0, 1)",
    file: "data/macrodata.csv",
    spec: { model: "arima", column: "infl", order: [1, 0, 1], steps: 4 },
    about:
      "Quarterly US inflation (annualized, in percent), with a forecast four quarters ahead.",
    source:
      "Federal Reserve Bank of St. Louis and US Bureau of Labor Statistics, as compiled in " +
      "statsmodels' macrodata data set. Public domain.",
  },
];
