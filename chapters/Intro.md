---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  name: python3
  display_name: 'Python 3'
numbering: false

---
(chapter:intro)=
# Data Analysis Techniques 890F3 ![ML is stats](/figures/ml-is-stats.png)


This module teaches the probability and statistics needed to draw reliable conclusions from data, with every method implemented in Python. These notes are the core material: 13 chapters in two volumes, each with Python you can run in your browser, plus [workshops](../workshops/Workshops.md) with solutions and appendices on coding and mathematics. Around 60 students take the module each year, from MSc Data Science, MSc Physics, MPhys, PhD and other courses.

::::{grid} 1 1 2 2

:::{card} Part 1: Probability & Statistics
The foundations: describing data, probability, the Normal distribution and hypothesis testing.

1. [Terminology & Concepts](#chapter:tandc)
2. [Probability Essentials](#chapter:pe)
3. [Describing Data](#chapter:dd)
4. [The Normal Distribution](#chapter:norm)
5. [Hypothesis Tests](#chapter:hyp)
6. [Normal Tests](#chapter:normt)

From 2027/28 (planned), Part 1 becomes prerequisite material to study before the module starts.
:::

:::{card} Part 2: Parameter Estimation & Fitting
Estimating parameters and their uncertainties, fitting and comparing models, and Bayesian inference.

7. [Estimators Intro](#chapter:ei)
8. [Discrete Probabilities & Likelihoods](#chapter:pmf)
9. [Continuous Probabilities & Likelihoods](#chapter:pdf)
10. [Maximum Likelihood Estimation](#chapter:mle)
11. [Linear Regression](#chapter:lse)
12. [Bayesian Inference](#chapter:bay)
13. [Predicting the Future](#chapter:mcmc)

From 2027/28 (planned), Part 2 is what we cover in term.
:::

::::

---

## How to approach these notes

The vast majority of humans are in a state of **Unconscious Ignorance**[^unknownunknowns] when it comes to statistics and probability, and choosing to leave that very comfortable state is brave and noble in my opinion. And entirely achievable. In my experience as a student and educator **it takes at least three passes to really understand something new**; this is very likely to be the case for the more advanced topics we will explore in Part 2, but there are "gotchas" even in the Part 1 topics.
  * 🌵 First Rodeo: we find out that there are things we don't understand: **Conscious Ignorance**. 
  * 🌵🌵 Second Rodeo: we figure out what those things mean for us: **Conscious Competence**.
  * 🌵🌵🌵 Third Rodeo: we get an instinct for how to apply them: **Unconscious Competence**.

[^unknownunknowns]: Unconscious Ignorance: I don't know anything, and I am not aware that I don't know anything. See the [Rumsfeld Matrix](https://en.wikipedia.org/wiki/There_are_unknown_unknowns)


:::{tip} Avoiding Overwhelm
If this is your first rodeo and you try to absorb everything at once, you might be tempted to embark on a frenzy of downloading/opening (or - god forbid - printing 😱) "all the things". If you do that you will find yourself in a situation of lots of open browser tabs, an impending feeling of doom, and no more insight than you had before you looked at this page.

My advice is to make yourself comfortable, and follow the suggested module structure in these notes. These resources are not going anywhere, and the notes will refer to them at the appropriate moments.
:::

---

## Using these notes

The chapters are in the menu to the ←left of this page, grouped into Part 1 and Part 2; the contents of each page are in the menu to the right→.

:::{warning} Code does not run automatically online
If you are viewing these notes at [dorksquith.github.io/DataAnalysisTechniques](https://dorksquith.github.io/DataAnalysisTechniques/), the code cells will not execute automatically.

- **Recommended:** clone the notes and execute them locally (instructions in the dropdown below).
- **Online:** press the "power button" ⏻ on the right below the page heading to connect the jupyter server, then the "play button" ▷ to run the python on that page.
:::

::::{dropdown} Clone and execute locally

For the commands below, you need 

1. A **Terminal**: On **mac osx**, Terminal comes pre-installed. Find it using spotlight. On **windows**, see [here](https://learn.microsoft.com/en-us/windows/terminal/install)

2. **Python**: On **mac osx**, you first need to [install Xcode command line tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools). On **mac osx** or **windows**, download the latest python installer for your OS from [here](https://www.python.org/downloads/)

3. **Git**: Follow the three steps for your OS [here](https://docs.github.com/en/get-started/git-basics/set-up-git#setting-up-git)

```bash
  # Clone the repository and go to folder
  git clone https://github.com/dorksquith/DataAnalysisTechniques.git
  cd DataAnalysisTechniques

  # Pick up any recent changes since you last cloned - there will be regular updates 
  git pull

  # Create and activate virtual python environment  
  python3 -m venv .venv

  # on mac osx or unix
  source .venv/bin/activate
  #on windows
  .venv\Scripts\activate

  # Install dependencies  
  pip install -r requirements.txt

  # run the jupyter book and open in browser by pasting http://localhost:3000 into eg chrome 
  jupyter book start --execute
```
::::

(coursework)=
::::{dropdown} Quick Start (Coursework) Instructions

If you have set up python, pip on your computer and are in a folder containing the myst.yml, requirements.txt, and eg Report.md files (for example if you are in one of the template coursework folders I have provided), you can run these steps:

```
# 1. Create virtual python environment

python3 -m venv .venv

# 2. Activate virtual python environment

# on mac osx or unix
source .venv/bin/activate

# on windows
.venv\Scripts\activate

# 3. Install dependencies  

pip install -r requirements.txt

# 4. Execute the jupyter book

jupyter book start --execute

```
::::

**Exercises**
: The [workshops](../workshops/Workshops.md) have exercises with worked solutions.

**Prerequisites**
: I have tried to write this assuming the smallest possible amount of math background for Part 1. If you have not had the privilege of meeting **integrals** before, see [HELM 13](https://www.lboro.ac.uk/media/media/schoolanddepartments/mlsc/downloads/HELM%20Workbook%2013%20Integration.pdf), for **matrices**, see [HELM 7](https://www.lboro.ac.uk/media/media/schoolanddepartments/mlsc/downloads/HELM%20Workbook%207%20Matrices.pdf), and for **exponentials and natural logs**, see [HELM 6](https://www.lboro.ac.uk/media/media/schoolanddepartments/mlsc/downloads/HELM%20Workbook%206%20Exponential%20and%20Logarithmic%20Functions.pdf)

---

## Part 1: Probability & Statistics

Learning objectives for each topic are in the dropdowns below. Please do not hesitate to add your own - we are all on our own journeys.

[//]: # ( Terminology & Concepts)
[//]: # ( Relies on: N/A)
[//]: # ( Notes: Week2-RandomVars/Data.tex random numbers:Week7-Tools/Tools.tex  )
[//]: # ( numpy: sum,min,max,mean,var,std,random )
[//]: # ( scipy.stats: uniform, norm )
[//]: # ( matplotlib.pyplot: plot, hist, scatter )
[//]: # ( openstax: https://openstax.org/books/introductory-statistics-2e/pages/1-practice )
(los:Term)=
:::{dropdown} Terminology & Concepts
- [ ] Define hypothesis, model, theory
- [ ] Understand the distinction between a population and a sample
- [ ] Give examples of a random variable, a parameter, and a summary statistic
- [ ] Describe the difference between Discrete and Continuous RVs, and give examples of each
- [ ] Generate uniformly distributed and normally distributed pseudorandom numbers
- [ ] Calculate the mean, variance, and standard deviation of a dataset
- [ ] Make simple ```plot```,  ```hist``` and ```scatter``` in matplotlib
:::

[//]: # ( Probability Essentials)
[//]: # ( Relies on: N/A)
[//]: # ( Notes: Week1-Probability/Probability.tex )
[//]: # ( python: set, range, issubset)
[//]: # ( scipy.stats: randint, norm )
[//]: # ( matplotlib.pyplot: stem )
[//]: # ( openstax: https://openstax.org/books/introductory-statistics-2e/pages/3-practice)
(los:Prob)=
:::{dropdown} Probability Essentials
- [ ] Summarise the Frequentist and Bayesian interpretations of probability
- [ ] Understand and express relationships between sets ($\subset$, $\cap$, $\cup$, $A'$)
- [ ] Correctly interpret Venn diagrams
- [ ] Calculate the Union and Intersection of sets
- [ ] Describe the meaning of Independent and Mutually Exclusive (Disjoint) sets
- [ ] Calculate the Conditional Probability from a Contingency Table
- [ ] Describe the terms in Bayes' Theorem
:::



[//]: # ( Describing Data)
[//]: # ( Relies on: )
[//]: # ( Notes: https://canvas.sussex.ac.uk/courses/37537/pages/11-describing-data)
[//]: # ( numpy: random, stack, shape, cov, corrcoef)
[//]: # ( scipy.stats: randint, norm )
[//]: # ( matplotlib.pyplot: stem )
[//]: # ( openstax: 2.5 and 2.7 )

(los:Data)=
:::{dropdown} Describing Data
- [ ] Explain what is meant by the Expectation and how it relates to the Mean
- [ ] Describe in words the statement of the Law of Large Numbers (LLN)
- [ ] Calculate the Expectation for discrete and continuous probability distributions.
- [ ] Express the True Variance in terms of the Expectation
- [ ] Understand the terms in the Covariance Matrix
- [ ] Calculate covariance with numpy
- [ ] Be aware of the different results returned by numpy's cov and var, and how to harmonise
- [ ] Calculate the linear correlations between two datasets with numpy
- [ ] Understand that an absence of linear correlations does not imply independence 
:::


[//]: # ( The Normal Distribution)
[//]: # ( Relies on: )
[//]: # ( Notes: )
[//]: # ( numpy: linspace)
[//]: # ( scipy.stats: pdf, cdf, multivariate_normal)
[//]: # ( matplotlib.pyplot: semilogy)
[//]: # ( pandas: DataFrame)
[//]: # ( seaborn: JointGrid.plot_joint, kdeplot, JointGrid.plot_marginals, histplot)
[//]: # ( openstax: )
(los:Norm)=
:::{dropdown} The Normal Distribution
- [ ] Explain why the normal distribution is so prevalent
- [ ] Explain why the CDF, rather than PDF, must be used for calculating probabilities for continuous RVs
- [ ] Plot the Normal PDF and CDF 
- [ ] State the formula for calculating the Z value, and calculate Z values
- [ ] Describe the terms present in the Gaussian PDF
- [ ] Describe the location and scale parameters, and demonstrate the effect of changing them
- [ ] State the Central Limit Theorem (CLT)
:::


[//]: # ( Hypothesis Tests)
[//]: # ( Relies on: )
[//]: # ( Notes: )
[//]: # ( numpy: )
[//]: # ( scipy.stats: sf, ppf)
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:Hypo)=
:::{dropdown} Hypothesis Tests
- [ ] Understand the impact of allowing bias to pollute science 
- [ ] State the criteria for constructing a hypothesis test
- [ ] Explain what is meant by Critical Regions and Significance Levels
- [ ] Explain the elements in a Confusion Matrix (True/False Positive/Negative)
- [ ] Distinguish between Type 1 and Type 2 Errors
- [ ] Know what can and cannot be inferred from a p value
- [ ] Calculate the p value for a given Test and dataset
- [ ] Calculate p values from Z values and vice versa
- [ ] Understand the meanings of the terms Confidence Level, Significance, Purity, and Efficiency. 
- [ ] Interpret a ROC curve
:::


[//]: # ( Normal Tests)
[//]: # ( Relies on: )
[//]: # ( Notes: )
[//]: # ( numpy: )
[//]: # ( scipy.stats: sf, ppf)
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:NormTests)=
:::{dropdown} Normal Tests
- [ ] State what it means for data to be Independent and Identically Distributed (IID)
- [ ] Define the Standard Error on the Mean (SEM)
- [ ] Calculate the SEM 
- [ ] Understand the limitations introduced by small datasets
- [ ] Design a Z Test to compare the mean of a dataset with the null hypothesis, and calculate the test statistic
- [ ] Describe the T Test and state when it is preferred over the Z Test
- [ ] Design a T Test to compare the means of two datasets, and calculate the test statistic
- [ ] Design an F Test (ANOVA) to compare the variances of two datasets, and calculate the test statistic
:::


---

## Part 2: Parameter Estimation & Fitting

Learning objectives for each topic are in the dropdowns below. Please do not hesitate to add your own - we are all on our own journeys.



[//]: # ( Estimation Essentials)
[//]: # ( Relies on: )
[//]: # ( Notes: bootstrap: Week11-MCMC/MCMC-Part1.tex, rest:Week7-Tools/Tools.tex )
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:Estimation)=
:::{dropdown} Estimation Essentials
- [ ] Describe Point and Interval Estimation with examples
- [ ] Define Consistency, Bias, and Minimum Variance and explain their importance for estimators
- [ ] Understand the relationship between Bias, Variance, and Mean Squared Error
- [ ] Explain the Bootstrap Method and implement it to estimate parameter uncertainties
:::


[//]: # ( Discrete Probabilities & Likelihoods)
[//]: # ( Relies on: )
[//]: # ( Notes: Bayes revisited Week10-Bayesian/BayesianStats.tex, Likelihood:Week7-Tools/Tools.tex pmfs: Week4-PDFs/SpecialPDFs.tex Week8-Estimators/MaxLike.tex )
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )

(los:PMFLikelihood)=
:::{dropdown} Discrete Probabilities & Likelihoods
- [ ] Explain what is meant by a Bernoulli Trial
- [ ] Plot the Bernoulli PMF for some data
- [ ] Show that the Bernoulli PMF is a valid probability distribution
- [ ] Calculate Bernoulli probabilities using the PMF
- [ ] Show that the Expectation of $K\sim \mathsf{Bernoulli}(p)$ is $p$ and its Variance is $p(1-p)$
- [ ] Explain the relationship between the Bernoulli and Binomial distributions and parameters
- [ ] Calculate the Binomial Coefficient
- [ ] Calculate the Expectation and Variance for $K\sim \mathsf{Binomial}(n,p)$
- [ ] Estimate the fairness of a coin using the Binomial Likelihood
- [ ] Describe the properties of $K\sim \mathsf{Poisson}(\lambda)$
- [ ] Calculate and use the Poisson Likelihood
- [ ] Derive the MLE $\hat{p}$ from Binomial data and interpret it
- [ ] Derive the MLE $\hat{\lambda}$ from Poisson data and interpret it
:::


[//]: # ( Continuous Probabilities & Likelihoods)
[//]: # ( Relies on: )
[//]: # ( Notes: Bayes revisited Week10-Bayesian/BayesianStats.tex, Likelihood:Week7-Tools/Tools.tex pmfs: Week4-PDFs/SpecialPDFs.tex )
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:PDFLikelihood)=
:::{dropdown} Continuous Probabilities & Likelihoods
- [ ] Show that the Uniform PDF is valid
- [ ] Calculate the Expectation for $X\sim \mathsf{Uniform}(a,b)$
- [ ] Write down the PDF for $X\sim \mathsf{Expon}(\lambda)$
- [ ] Compare $X\sim \mathsf{Expon}(\lambda)$ with $K\sim \mathsf{Poisson}(\lambda)$, explaining why one is continuous and the other discrete
- [ ] Explain the Memoryless property of $\mathsf{Expon}(\lambda)$
- [ ] Derive the MLE $\hat{\lambda}$ from Exponential data and interpret it
:::


[//]: # ( ChangingVariables)
[//]: # ( Relies on: CDF, inverse function, Jacobian of partial derivatives, determinant)
[//]: # ( Notes: Week3-Funcs/Funcs.tex )
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )


[//]: # ( Maximum Likelihood Method)
[//]: # ( Relies on: Log rules, partial derivatives, expectation algebra, Taylor series for graphical, bias, LLN, chain and product rules, LOTUS )
[//]: # ( Notes: Week8-Estimators/MaxLike.tex )
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )

(los:MLM)=
:::{dropdown} Maximum Likelihood Method
- [ ] Write down the log-likelihood for a dataset and find the MLE by differentiation
- [ ] Derive the MLEs $\hat\mu$ and $\hat\sigma^2$ for Normal data
- [ ] Explain what the Hessian (curvature) of the log-likelihood represents physically
- [ ] Describe the three methods for estimating MLE parameter uncertainties: Monte Carlo, Fisher Information, and the Graphical method
- [ ] Define the Fisher Information and Information Matrix, and state the Cramér–Rao (Minimum Variance) Bound
- [ ] Compare nested models using the Log Likelihood Ratio test and Wilks' theorem
- [ ] Calculate AIC and BIC and use Akaike weights to quantify relative model support
:::


[//]: # ( Linear Regression)
[//]: # ( Relies on: Log Like Normal, Poisson, refers to MLE, Cramers rule, Taylor expansion, Hessian)
[//]: # ( Notes: Week9-Fits-Tests/LeastSquares.tex)
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )

(los:LSQ)=
:::{dropdown} Linear Regression
- [ ] Understand what Residuals are and how they quantify fit quality
- [ ] Derive the method of Least Squares and obtain the best-fit parameters
- [ ] Estimate parameter uncertainties from the LSQ covariance matrix
- [ ] State the $\chi^2$ goodness-of-fit statistic and interpret it relative to the degrees of freedom
- [ ] Explain what happens when you call ```fit``` (scipy/numpy)
- [ ] Know how to identify and handle outliers
- [ ] Apply model selection criteria (LLR, AIC, BIC) to compare regression models
:::

[//]: # ( Model Tests)
[//]: # ( Relies on: Least Squares, normal tests, degrees of freedom, variance and expectation)
[//]: # ( Notes: Week9-Fits-Tests/TestStatistics.tex s18-s26 Chi Squared and the Standard Normal RV)
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )


[//]: # ( Bayesian Inference)
[//]: # ( Relies on: )
[//]: # ( Notes: Week10-Bayesian/BayesianStats.tex)
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:Bayes)=
:::{dropdown} Bayesian Inference
- [ ] Apply Bayes theorem to Bernoulli data
- [ ] Correctly apply the distinction between $P(\mathsf{sick}|\mathsf{test}^+)$ and $P(\mathsf{test}^+|\mathsf{sick})$
- [ ] Describe the meaning of the terms prior, evidence, and posterior
- [ ] Understand the meaning and use of conjugate priors
- [ ] Recognise the kernel of the $\mathsf{Beta}(\alpha, \beta)$ PDF and describe what the parameters mean
- [ ] Recognise the kernel of the $\mathsf{Gamma}(\alpha, \beta)$ PDF and describe what the parameters mean
- [ ] Calculate the Maximum A Posteriori (MAP) and Credible Interval
- [ ] Explain the difference between a Credible Interval and a Confidence Interval
- [ ] Understand what a Posterior Predictive distribution is
:::

[//]: # ( Predictions)
[//]: # ( Relies on: )
[//]: # ( Notes: Week11-MCMC/MCMC-Part1.tex)
[//]: # ( numpy: )
[//]: # ( scipy.stats: )
[//]: # ( matplotlib.pyplot:)
[//]: # ( openstax: )
(los:Predictions)=
:::{dropdown} Predictions
- [ ] Understand the method of Markov Chain Monte Carlo (MCMC)
- [ ] Describe the Metropolis Hastings algorithm
- [ ] Make a predictive sampling distribution with the Metropolis Hastings algorithm 
- [ ] Demonstrate the importance of Hyperparameter Tuning
:::


---

## Resources


### Bookmarks

I recommend Bookmarking these 3 excellent resources:

* **[Good Research Code Handbook](https://goodresearch.dev/)**: A clear, concise, and friendly guide to setting up github, python environment with coding tips. I 💜 this.

* **[Probability Playground](https://probabilityplayground.com/normal.html)**: A great resource for visual learners to enhance understanding of PDFs. Also useful as a quick lookup when deciding which PDF is appropriate. I 💜 this.

* **[Stat Proofs](https://statproofbook.github.io/I/PbT)**: Hallelujah! Almost all the proofs you will ever need. I 💜 this.


### Computing 

* **[Scientific Python](https://lectures.scientific-python.org/)**: Superb long-term reference. I expect it will help you in this module and beyond.

[//]: # ( https://realpython.com/numpy-scipy-pandas-correlation-python/#correlation)





### Math

The cacti show which rodeo each resource suits.

* 🌵 **[Math Methods A](#chapter:mma)**: an appendix in these notes covering functions, logarithms, differentiation, and integration.
* 🌵 **[Helping Engineers Learn Math (HELM)](https://www.lboro.ac.uk/departments/mlsc/student-resources/helm-workbooks/)**: If your math is rusty, I recommend looking at the relevant workbooks here.
* 🌵🌵 **[Math Methods B](#chapter:mmb)**: an appendix in these notes collecting the longer derivations referenced from the main chapters: the Gamma function, variable transforms, proofs of variance estimator bias and MSE, the Delta Method, and the Cramér–Rao bound.
* 🌵🌵 **[Stats Course by Glen Cowan](https://www.pp.rhul.ac.uk/~cowan/stat_course.html)**: If this is not your first rodeo, this is a good lecture course to dip into for more challenging work. It is the one I followed as a PhD student, and is geared towards particle physicists. 
* 🌵🌵🌵 **[Graduate Lectures on Statistics by Mark Thomson](https://www.hep.phy.cam.ac.uk/~thomson/lectures/lectures.html)**: If this is not your second rodeo, this is an excellent set of very condensed notes - best suited to experts who need to brush up. Also geared towards particle physicists.

### Beyond continuous data

:::{note} Scope: Continuous and Numerical Data
These notes focus on continuous and numerical data — the setting where probability distributions, means, variances, and correlations apply directly. **Categorical data** (nominal labels, ordinal ratings, text fields) requires encoding and preprocessing before most of these techniques can be applied. We work through one categorical example in the Bayesian Inference feedback class (on Canvas). If your data includes categorical variables, the following are apparently good starting points:
- [Scikit-learn preprocessing guide](https://scikit-learn.org/stable/modules/preprocessing.html): encoding strategies including one-hot encoding and ordinal encoding
- Géron, *Hands-On Machine Learning* (O'Reilly), Ch. 2: a practical walkthrough of the full data pipeline including categorical handling
- [fastai tabular tutorial](https://docs.fast.ai/tutorial.tabular.html): a modern deep-learning perspective on mixed categorical/numerical (tabular) data
:::

---

## Contributors

- Tom Stevenson (teaching assistant, 2026–present) wrote the [Unix Cheatsheet](#chapter:unixcs) and runs the workshops.
- Thiago Sogo Bezerra (teaching assistant, 2025/26) helped develop the workshops, including the Gaussian contour levels.

% TODO: thank the previous module conveners here, once they have agreed, e.g. "These notes build on lecture material by previous conveners of 890F3, [names]."
