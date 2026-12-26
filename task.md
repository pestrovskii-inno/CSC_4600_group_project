# ![A logo of a universityAI-generated content may be incorrect.][image1]

# **CCS/CSC4600 Mini Project (25%)**

# **Predictive Modelling, Projection & Interactive Dashboard** 

## **Overview**

In groups of 3–4 students, you will build a complete data mining application on a new data set: prepare the data, predict an outcome, project future values, and present the results in an interactive dashboard. The project is worth 25% of your final grade and ends with a presentation and live dashboard demo in Weeks 12–13.

| Item | Detail |
| :---- | :---- |
| Course | CSC4600 Data Mining |
| Weight | 25% |
| Group size | 3–4 students |
| Topics assessed | 4 Pre-processing · 5 Functions of data mining · 6 Data mining techniques · 7 Data modelling effectiveness · 8 Data mining in practice |
| Released | Week 5 |
| Proposal update | Week 6 |
| Presentation and demo | Weeks 12–13 |
| Final report | Week 12 (exact date announced on the course page) |
| Submission | PutraBLAST, one submission per group; name the report file by your group number, e.g. CSC4600\_MP\_Group05.pdf |

The pair assignment described the data (descriptive analytics). The mini project adds **prediction** (what will happen to one case?) and **projection** (what will the totals look like in the coming months?), delivered through a dashboard a decision-maker can use.

## **Learning outcomes**

By completing this project, you will be able to:

1. Prepare a real data set for modelling without data leakage, following the knowledge discovery process.  
2. Build and evaluate prediction models, show measured improvement through tuning, feature selection and extraction, combined techniques and efficiency checks, and explain the final model.  
3. Project future values of a key measure and compare scenarios.  
4. Present results to a decision-maker through an interactive dashboard, and evaluate the model's limits responsibly.

## **Dataset requirements**

**Important:** the mini project data set must be **different from the data set used in the pair assignment** by any member of the group. Reusing a pair-assignment data set, even with new questions or extra columns, will not be approved.

The data set must support both prediction and projection, so it needs a **target attribute** and a **time dimension**. It must be approved at the Week 6 proposal update.

| Requirement | Minimum |
| :---- | :---- |
| Different data | not the data set of any group member's pair assignment, and not Titanic or other lecture data |
| Size | at least 3,000 records and 10 attributes |
| Target for prediction | a clear class label (classification) or numeric value (regression), e.g. churn yes/no, delay minutes, sales amount |
| Time dimension | a date or period covering at least 24 time points (e.g. 24 months, 104 weeks) so that a trend or season can be projected |
| Source | public and citable; may combine several sources (e.g. sales \+ holidays \+ weather) |
| Privacy | no personal identifiers; de-identified data only |

**Suggested sources:** data.gov.my and OpenDOSM, Kaggle Datasets, UCI Machine Learning Repository, World Bank and WHO open data.

**Example project ideas:**

* Retail: predict whether a customer will return; project monthly sales for the next 6 months.  
* Public health: predict high-risk dengue weeks by district; project weekly cases for the next quarter.  
* Transport: predict train or flight delays; project monthly ridership.  
* Energy: predict peak-demand days; project electricity consumption for the next year.  
* Agriculture: predict crop yield class; project production under different rainfall scenarios.

## **The task**

Choose a stakeholder and a data set (see Dataset requirements), then complete the five steps below. The rubric at the end shows how each part is marked.

1. **Define the problem and prepare the data.** Name the stakeholder, one prediction question and one projection question, and the success metric. Build a leakage-free pre-processing pipeline (Chapter 4).  
2. **Predict.** Compare a baseline and at least three techniques from Chapter 6 using cross-validation and suitable metrics, then improve the best models through the Chapter 7 experiments below (tuning, feature selection and extraction, combined techniques, efficiency). Explain the final model (feature importance or SHAP).  
3. **Project.** Aggregate the data over time and project at least 6 future periods with two methods, validated on the most recent periods, with a range and one what-if scenario.  
4. **Build the dashboard.** Three views – overview, prediction and projection – with at least one working filter and a scenario selector.  
5. **Test and evaluate.** Check the results against your success metric, apply the Chapter 8 responsible data mining checklist, and report what works and what does not.

### **Model improvement experiments (Chapter 7\)**

After the first models in step 2, run a series of experiments to improve the prediction model and show each improvement with evidence. Cover **all four areas** below. Change one thing at a time, keep the same cross-validation folds and metric, and compare every result with the previous best.

| Area | What to do (minimum) | Evidence to report |
| :---- | :---- | :---- |
| 1 Tuning method | Tune the hyperparameters of at least two models with two methods: grid or random search, and Bayesian optimisation (e.g. Optuna). Tune inside cross-validation so the test set is never used for tuning. | Search space, best settings, score before and after tuning |
| 2 Feature selection and extraction | Compare one filter method (e.g. mutual information, chi-square), one wrapper or embedded method (e.g. RFE, L1/LASSO, tree importance) and one extraction method (PCA). Do the selection inside the cross-validation pipeline. | Number of features vs score; the chosen feature set and why |
| 3 Combination of mining techniques | Combine models with at least two ensemble approaches: bagging (random forest), boosting (XGBoost, LightGBM or gradient boosting), and voting or stacking. Optional: combine across functions, e.g. cluster segments as a new feature, or one model per cluster. | Ensemble vs best single model, with the spread across folds |
| 4 Model efficiency | Measure training time, prediction time per record and model size for the main candidates; discuss the accuracy–efficiency trade-off and choose the final model for the stakeholder's setting. | Efficiency table; reason for the final choice |

**Experiment log.** Record every run in one table: experiment ID, the single change from the previous best, the metric (mean ± std across folds), training time, and whether the change was kept. Run **at least 8 experiments**, and include the ones that did not help: an honest negative result is acceptable. Finish with an **improvement path** chart showing the score from the baseline to the final model, one step per accepted change.

| Exp | Change from previous best | CV F1 (mean ± std) | Train time (s) | Kept? |
| :---- | :---- | :---- | :---- | :---- |
| E3 (example) | Random search on max\_depth and min\_samples\_leaf | 0.71 ± 0.03 | 4.2 | Yes |

You may use any tool (Python with scikit-learn, Power BI, Tableau, Streamlit or Plotly Dash). Confirm your data set and questions with the lecturer at the Week 6 proposal update before you start modelling.

## **Milestones**

Submit or present each item by the week shown. The proposal update and the progress check are reviewed for feedback; they are marked as part of the final report and presentation.

| Week | Milestone | What to submit or show |
| :---- | :---- | :---- |
| W5 | Brief released | Form your group and start looking for a data set |
| W6 | Proposal update | In-class group presentation, 2–3 slides: stakeholder, prediction and projection questions, data set (link, size, period), first data-quality findings, planned techniques, dashboard sketch, and each member’s task assignment (from Team roles and expectations). The data set is approved here. |
| W9 | Progress check | Short in-class demo: clean data, baseline and first model results, first improvement experiments (experiment log), first projection |
| W12 | Final submission | Report (maximum 12 pages), slides (10–12) and code repository with README, submitted before the first presentation slot |
| W12–W13 | Presentation and demo | 10-minute presentation with live dashboard demo \+ 5 minutes Q\&A; every member presents a part |
| W12–W14 | Teammates evaluation | Teammate evaluation form given out in W12; each member completes it by W14 |

### **Team roles and expectations**

Give each member one main role by Week 6 and name the roles in your proposal slides. In a group of three, the project lead also runs the responsible data mining check, and the projection analyst and the dashboard lead share the dashboard.

| Role | Team member name | Main tasks | Leads at milestone | Evidence of contribution |
| :---- | :---- | :---- | :---- | :---- |
| Project lead and data engineer |  | Coordinates the team and task list; sources and documents the data; builds the leakage-free pre-processing pipeline; submits deliverables | W6 proposal update | Data card, pipeline code, meeting notes, task list |
| Prediction modeller |  | Trains the baseline, three techniques and one ensemble; cross-validation, model explanation, and the Chapter 7 improvement experiments with the experiment log | W9 progress check | Model comparison table, experiment log, notebook commits |
| Projection analyst |  | Builds the time series; two projection methods; time-series validation; range and what-if scenario | W9 progress check | Projection charts, error table, scenario results |
| Dashboard and story lead |  | Builds the three-view dashboard; leads the slides and data story; runs the responsible data mining check | W12–W13 presentation | Dashboard file or link, slides, checklist |

Every member, whatever their role, is expected to:

* attend group meetings and the W6, W9 and W12–W13 sessions;  
* commit their own work to the shared repository, so that each person’s contribution is visible;  
* present their own part and answer questions on any part of the project;  
* help with integration and testing in Weeks 9–12, not only their own part;  
* complete the teammates form honestly by Week 14\.

## **Marking rubric (25 marks)**

| Criterion | Marks | Excellent (full marks) | Satisfactory (about half) | Weak (little or none) |
| :---- | :---- | :---- | :---- | :---- |
| Data and preparation | 3 | Clear stakeholder and questions; data card; leakage-free pipeline with every step justified | Pipeline works but steps are not justified, or there is a leakage risk | No clear question, or preparation missing |
| Prediction modelling | 3 | Baseline and three Chapter 6 techniques; cross-validation with suitable metrics; final model explained (feature importance or SHAP) | Several models but weak evaluation (single split, wrong metric) or no explanation | One model only, or no evaluation |
| Model improvement experiments (Chapter 7\) | 4 | All four areas covered (tuning, feature selection and extraction, combined techniques, efficiency); one change at a time on the same folds; experiment log of 8+ runs and an improvement path from baseline to final model | Only two or three areas covered, or improvements not measured on the same folds | No experiments beyond default models |
| Projection | 3 | Trend and season described; two methods validated on recent periods; range shown; meaningful what-if scenario | One method only, or no validation or range | No projection |
| Report and responsible data mining | 2 | Well structured and cited; Chapter 8 checklist applied honestly; realistic limitations; notebook runs | Report incomplete in places, or checklist superficial | Key report sections missing |
| Dashboard demo | 3 | Three working views; filters and scenario selector work live; clean design | Dashboard works only in part, or shows descriptive views only | No working dashboard |
| Presentation and Q\&A | 2 | Clear story for the stakeholder; every member presents and answers confidently; on time | Some members cannot explain their part, or over time | Members cannot explain the work |
| Teammates evaluation (individual) | 5 | Marked by your own group members on the teammates form, judged against your role’s main tasks and the expectations in Team roles and expectations: the average of their marks for you, out of 5 | – | 0 if you do not submit your own teammates form |
| **Total** | **25** |  |  |  |

The teammates evaluation is an individual mark: it is the average of the marks your own group members give you on the teammates form, out of 5\. All other criteria are group marks.

## **Deliverables**

Submit the final package on PutraBLAST in Week 12, before the first presentation slot, one submission per group. The presentation and demo take place in your class slot in Weeks 12–13.

| Item | Format | Limit |
| :---- | :---- | :---- |
| Report | PDF named by group number (CSC4600\_MP\_Group\<No\>.pdf) | 12 pages, excluding appendices |
| Presentation slides | PDF or PPTX | 10–12 slides |
| Code repository | GitHub link (or zip) with a README and a link to the data | No passwords or keys |
| Interactive dashboard | .pbix / .twbx file or app link | Must open and run for the demo |
| Teammates evaluation | Teammate evaluation form, one per member (given out in W12) | Complete by W14 |

### **What to submit on PutraBLAST**

One member uploads all the files below in **one** group submission, using these file names (replace \<No\> with your two-digit group number, e.g. 05).

| \# | File | File name | Notes |
| :---- | :---- | :---- | :---- |
| 1 | Report | CSC4600\_MP\_Group\<No\>.pdf | Max 12 pages excluding appendices; title page with group number, members, matric numbers and passport-size photos |
| 2 | Presentation slides | CSC4600\_MP\_Group\<No\>\_Slides.pdf (or .pptx) | 10–12 slides; the version you will present |
| 3 | Code | CSC4600\_MP\_Group\<No\>\_Code.zip | Notebooks and scripts with outputs, plus a README with the GitHub link and how to run; no passwords or keys |
| 4 | Dashboard | CSC4600\_MP\_Group\<No\>\_Dashboard.pbix / .twbx, or the app link in the README | Must open and run for the demo |
| 5 | Data | link in the README (or CSC4600\_MP\_Group\<No\>\_Data.zip if under 25 MB) | Raw and prepared data, with the source |
| 6 | Turnitin similarity report | CSC4600\_MP\_Group\<No\>\_Turnitin.pdf | First page showing the similarity score |

The teammates evaluation form is **not** part of the group upload: each member submits their own form separately by Week 14\.

### **Turnitin check**

The report is checked with Turnitin for both similarity and AI-generated writing.

| Turnitin class | Detail |
| :---- | :---- |
| Class ID | 56048146  |
| Enrolment key | PTY8-AE6R-P9ZV-XPQ7  |

Enrol in the Turnitin class with these details before Week 12, and submit the report there as well as on PutraBLAST.

* **Similarity:** must be below 20%. You can see your similarity report after submitting, so check it and revise before the deadline.  
* **AI writing:** must be below 20%. Only the lecturer can see the AI report, so you will not see this score before marking. Produce the work yourselves and write the report in your own words from the first draft. Do not plan to fix AI-generated text at the end.  
* **Penalty:** marks are deducted from the report if either score is 20% or above.

### **Report structure**

1. **Title page:** project title, stakeholder, group number, group members with matric numbers and a passport-size photo of each member, and each member’s role.  
2. **Introduction:** the stakeholder, the problem, the prediction and projection questions, and the success metric (about 1 page).  
3. **Data and preparation:** data card, quality findings, the pre-processing pipeline and leakage checks.  
4. **Predictive modelling:** baseline and techniques; cross-validation results table; the four Chapter 7 improvement experiments (tuning, feature selection and extraction, combined techniques, efficiency) with the experiment log and improvement path; explanation of the final model.  
5. **Projection:** time-series plot; two methods with validation errors; projected values with a range; what-if scenario.  
6. **Dashboard:** screenshots of the three views and how the stakeholder uses them.  
7. **Evaluation and responsible data mining:** results against the success metric, the Chapter 8 checklist, per-group results where possible, and limitations.  
8. **Conclusion and recommendations.**  
9. **References:** in APA style.  
10. **Appendices:** meeting notes, task list and the AI-tools statement.

### **Presentation structure (10 minutes \+ 5 minutes Q\&A)**

1. Stakeholder, problem and questions (1 minute).  
2. Data and models: preparation, model comparison, improvement experiments and the final model (3 minutes).  
3. Live dashboard demo: overview and prediction views (3 minutes).  
4. Projection and what-if scenario (2 minutes).  
5. Lessons learned and limitations (1 minute).

Every member presents a part and must be ready to answer questions on any part of the project. Have the dashboard open and running before your slot begins.

## **Rules**

* **Groups:** form groups of 3–4 within your lecture group by Week 5\. The lecturer will place anyone without a group.  
* **Data set:** must be different from the data set used in the pair assignment by any member of the group (see Dataset requirements).  
* **Teammates evaluation:** each member receives a teammate evaluation form in Week 12 and completes it confidentially by Week 14\. It gives each member’s individual teammates evaluation mark (5 marks).  
* **Original work:** cite every data source, library, tutorial and code example you use in the report and the README. Copying another group’s work will be investigated under the university’s academic integrity rules.  
* **AI tools:** you may use AI tools to learn, for example to explain a concept or an error message. You must not use them to do the work for you: no AI-written report text, analysis or code. List any AI tools you used and what for in the report. Every member must be able to explain the code and the results.  
* **Data privacy:** use public, de-identified data only. Do not upload personal data to public dashboards or AI chatbots (PDPA 2010, amended 2024).  
* **Late submission:** late work is penalised according to faculty policy.

[image1]: <data:image/png;base64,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>