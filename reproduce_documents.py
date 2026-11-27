"""Regenerate the project report and slides from executed notebook outputs.

Run from any directory: python path/to/reproduce_documents.py
The notebook remains the sole source of model fitting and evaluation.
"""
from pathlib import Path
import json
import os
import platform
import csv
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, Flowable
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.chart.data import CategoryChartData
from pptx.oxml.xmlchemy import OxmlElement

ROOT = Path(__file__).resolve().parent
RESULTS = json.loads((ROOT/'outputs/results.json').read_text(encoding='utf-8'))
FIG = ROOT/'outputs/figures'
TITLE = 'Online Shopping Purchase Intention Prediction Using K-Nearest Neighbours and Decision Tree Classification'
METRICS = {r['Model']: r for r in RESULTS['metrics']}
PREFERRED = RESULTS['preferred_by_cv']
BEST = METRICS[PREFERRED]
AUDIT = RESULTS['audit']
SENSITIVITY = {(r['Experiment'],r['Model']):r for r in AUDIT['sensitivity_metrics']}
DUPLICATES = AUDIT['duplicate_records']
GROUP_SPLIT = AUDIT['grouped_split']
with (ROOT/'outputs/cv_results.csv').open(newline='',encoding='utf-8') as stream:
    CV_ROWS=list(csv.DictReader(stream))
TRAIN_F1={name:float(next(r['mean_train_score'] for r in CV_ROWS if r['Model']==name and r['rank_test_score']=='1')) for name in METRICS}
NAVY, TEAL, ORANGE, INK = '#17344B', '#176B87', '#D47730', '#263846'

def find_font(bold=False):
    """Arial on Windows; DejaVu Sans on Linux. """
    filename = 'arialbd.ttf' if bold else 'arial.ttf'
    candidates = [Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/filename,
                  Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in candidates:
        if path.exists(): return str(path)
    raise FileNotFoundError('Install Arial or DejaVu Sans for Arabic-compatible PDF output.')

pdfmetrics.registerFont(TTFont('Main',find_font()))
pdfmetrics.registerFont(TTFont('MainBold',find_font(True)))
pdfmetrics.registerFontFamily('Main',normal='Main',bold='MainBold',italic='Main',boldItalic='MainBold')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyMain',fontName='Main',fontSize=10,leading=15,textColor=colors.HexColor(INK),spaceAfter=9))
styles.add(ParagraphStyle(name='HeadingMain',fontName='MainBold',fontSize=17,leading=22,textColor=colors.HexColor(NAVY),spaceAfter=13))
styles.add(ParagraphStyle(name='SubMain',fontName='MainBold',fontSize=11,leading=16,textColor=colors.HexColor(TEAL),spaceBefore=7,spaceAfter=5))
styles.add(ParagraphStyle(name='CoverMain',fontName='MainBold',fontSize=23,leading=31,textColor=colors.HexColor(NAVY),alignment=TA_CENTER,spaceAfter=22))
styles.add(ParagraphStyle(name='CaptionMain',fontName='Main',fontSize=8,leading=11,textColor=colors.HexColor('#516572'),spaceAfter=9))

story=[]
def p(text): story.append(Paragraph(text,styles['BodyMain']))
def h(text): story.append(Paragraph(text,styles['HeadingMain']))
def sub(text): story.append(Paragraph(text,styles['SubMain']))
def page(): story.append(PageBreak())
def fig(filename,width=475,maxheight=245,caption=None):
    image=ImageReader(str(FIG/(filename+'.png')))
    iw,ih=image.getSize()
    scale=min(width/iw,maxheight/ih)
    story.append(Image(str(FIG/(filename+'.png')),width=iw*scale,height=ih*scale))
    if caption: story.append(Paragraph(caption,styles['CaptionMain']))
def table(rows,widths=None):
    formatted=[[Paragraph(escape(str(v)),styles['CaptionMain']) for v in row] for row in rows]
    t=Table(formatted,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E3EEF2')),
                          ('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),
                          ('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor(TEAL)),
                          ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D9E2E6'))]))
    story.append(t)
    story.append(Spacer(1,10))

def footer(c,doc):
    c.setStrokeColor(colors.HexColor('#D8E4E9'))
    c.line(56,48,539,48)
    c.setFont('Main',8)
    c.setFillColor(colors.HexColor('#516572'))
    c.drawString(56,34,'Machine Learning | Online Shoppers')
    c.drawRightString(539,34,str(doc.page))

def make_report():
    story.clear()
    story.append(Spacer(1,38))
    p('<para alignment="center">MACHINE LEARNING PROJECT</para>')
    story.append(Spacer(1,25))
    story.append(Paragraph(TITLE,styles['CoverMain']))
    story.append(Spacer(1,24))
    story.append(Spacer(1,28))
    p('<para alignment="center">Dataset: UCI Online Shoppers Purchasing Intention</para>')
    p('<para alignment="center">Code, evaluation, report and presentation</para>')
    page()
    h('1. Abstract and study context')
    sub('Abstract')
    p(f'This project compares K-Nearest Neighbours (KNN) and Decision Tree classification for predicting whether an online shopping session ends in a purchase. The original UCI dataset contains 12,330 sessions, 17 predictors and the binary Revenue target. Purchases represent 15.47% of sessions. We retain the original records, reserve a stratified 20% test set and select configurations using stratified five-fold cross-validation on the remaining 80%. Numeric standardization supports KNN, while the tree uses unscaled numeric inputs. Both pipelines one-hot encode categorical attributes within training folds. {PREFERRED} has the higher mean validation F1. On held-out sessions its purchase F1 is {BEST["F1"]:.3f}, precision {BEST["Precision"]:.3f}, recall {BEST["Recall"]:.3f} and ROC-AUC {BEST["ROC_AUC"]:.3f}. These are offline predictive results, subject to random-split, feature-availability and generalization limitations.')
    sub('Introduction and problem statement')
    p('Purchase-intention prediction is a binary classification problem. A session has Revenue=True when it results in a purchase and Revenue=False otherwise. The aim is to compare a distance-based method with an interpretable rule-based method under the same evaluation conditions. The study asks which method better balances identifying purchasers and limiting false alarms, rather than maximizing accuracy alone.')
    sub('Objectives and scope')
    p('The objectives are to understand the data, visualize meaningful relationships, apply appropriate preprocessing, compare a small set of configurations and interpret the resulting errors. Exactly two primary algorithms are implemented. The majority-class accuracy reference is an arithmetic benchmark, not a third fitted classifier. No production deployment, causal revenue estimate or real-time system is claimed.')
    sub('Dataset source')
    p('Sakar and Kastro (2018) provide the Online Shoppers Purchasing Intention Dataset through the UCI Machine Learning Repository [1]. UCI describes sessions from different users within one year.')
    page()
    h('2. Dataset and data quality')
    table([['Item','Verified value'],['Rows and columns','12,330 rows; 18 columns (17 predictors + Revenue)'],['No purchase / purchase','10,422 / 1,908'],['Missing cells',RESULTS['missing_cells']],['Exact duplicate rows after first occurrence',RESULTS['duplicate_rows']],['Training / test sessions',f'{RESULTS["train_size"]:,} / {RESULTS["test_size"]:,}'],['Training / test purchases',f'{RESULTS["train_purchases"]:,} / {RESULTS["test_purchases"]:,}'],['Test rows with an exact record in training',RESULTS['exact_test_overlap_rows']]],[245,230])
    sub('Predictor groups and meaning')
    table([['Type','Features'],['Page counts','Administrative, Informational, ProductRelated'],['Durations','Administrative_Duration, Informational_Duration, ProductRelated_Duration'],['Other numeric','BounceRates, ExitRates, PageValues, SpecialDay'],['Categorical','Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend']],[110,365])
    p('The CSV has seven integer predictors, seven floating-point predictors, two object/string predictors and a Boolean Weekend field. Revenue is Boolean. Storage dtype does not determine modelling meaning: numeric codes for operating system, browser, region and traffic type are nominal categories. The notebook prints the complete per-column schema and descriptive statistics.')
    sub('Cleaning decisions')
    p(f'All records are retained. No imputation or outlier clipping is needed. The {DUPLICATES["excess_duplicate_rows"]} excess duplicate occurrences belong to {DUPLICATES["duplicate_groups"]} groups containing {DUPLICATES["rows_in_duplicate_groups"]} rows; the largest group has {DUPLICATES["largest_group"]} rows. All identical-predictor groups have consistent labels. In the original split, {DUPLICATES["original_test_overlap_rows"]} test rows across {DUPLICATES["original_overlap_groups"]} groups match training records; all are non-purchases. Identical aggregate features may describe different users. Section 9 tests robustness without deleting records.')
    p('The CSV is unchanged from the official archive. Its SHA-256 digest is recorded in outputs/results.json and checked after notebook execution. Logarithmic EDA displays change chart coordinates only, not stored data or model inputs.')
    page()
    h('3. Exploratory analysis: imbalance and distributions')
    p('All predictor-outcome EDA uses the 9,864 training sessions. The test sample remains reserved for final evaluation. Seven EDA figures cover outcome balance, distributions, correlations, visitor/month conversion and feature relationships.')
    fig('01_target_distribution',maxheight=190,caption='Figure 1. Counts and percentages in the training sample. Purchase is the positive class.')
    fig('02_numeric_distributions',maxheight=260,caption='Figure 2. Numeric distributions. log(1 + x) reveals skew without deleting zero-valued sessions.')
    p('The minority target makes accuracy insufficient: predicting no purchase for every session would achieve about 84.5% accuracy while detecting no purchasers. Page counts, durations and page values have long right tails. KNN therefore needs training-fitted scaling to keep large-unit variables from dominating distance. Scaling changes units but does not remove skew or make distributions Gaussian.')
    page()
    h('4. Exploratory analysis: conversion and relationships')
    fig('04_visitor_conversion',maxheight=180,caption='Figure 3. Visitor-type purchase conversion with session denominators; small groups warrant caution.')
    fig('05_month_conversion',maxheight=175,caption='Figure 4. Conversion by observed month; unobserved months are omitted, not assigned zero.')
    fig('06_outcome_relationships',maxheight=175,caption='Figure 5. Outcome-specific distributions. Outlier symbols are hidden for readability; records remain intact.')
    v=RESULTS['visitor_conversion'][0]
    p(f'{v["VisitorType"]} has the highest observed training conversion ({v["mean"]:.1%}, n={v["size"]:,}). Differences across groups or months may reflect traffic composition, campaigns or seasonality. PageValues and ExitRates show different distributions by outcome, with overlap. The notebook also includes the numeric correlation heatmap and a sampled engagement scatterplot. None of these relationships establishes a causal effect.')
    page()
    h('5. Methodology and experimental setup')
    sub('Split and leakage prevention')
    p('An 80/20 stratified split with random_state=42 yields 9,864 training and 2,466 test sessions. The split precedes relationship exploration. ColumnTransformer and Pipeline ensure that one-hot categories and scaling parameters are fitted separately within each training fold. The final selected pipelines are refitted on all training rows. Test records are never passed to fit or to the hyperparameter searches.')
    sub('Categorical encoding and numeric treatment')
    p('Both methods one-hot encode Month, OperatingSystems, Browser, Region, TrafficType, VisitorType and Weekend. Unseen categories map to zero indicator values using handle_unknown="ignore". In A, KNN standardizes ten numeric variables to training means and standard deviations. The tree passes numeric values through without scaling. No oversampling or class weighting is applied. A retains all predictors; the separately labelled B sensitivity removes only PageValues.')
    sub('K-Nearest Neighbours')
    p('KNN finds the k nearest training sessions in transformed feature space and predicts their majority class. The study uses uniform voting and Euclidean distance. Standardization matters because duration values and rate values have different scales. Small k can follow noise, whereas large k smooths local structure and may suppress minority predictions. The grid is k = 3, 5, 7 and 11 [2]. One-hot category dimensions also affect distance and are a limitation of this simple representation.')
    sub('Decision Tree')
    p('The tree recursively selects feature thresholds that reduce Gini impurity. It captures nonlinear splits and yields readable rules. A fully grown tree can memorize the training sample. max_depth in {3, 5, 7, None} and min_samples_leaf in {1, 5, 20} create 12 configurations controlling complexity. random_state=42 fixes stochastic tie handling. All other model settings remain at defaults [3].')
    sub('Selection and evaluation protocol')
    p('Both searches share exactly the same shuffled stratified five folds (seed 42), use purchase-class F1 and refit the best configuration. Four KNN and twelve tree candidates require 80 fold fits in total, followed by two training-set refits. Configuration ties follow GridSearchCV order. The preferred algorithm is fixed by training CV F1 before final test evaluation. No decision threshold is tuned [4].')
    p('Precision measures the proportion of predicted purchases that are correct. Recall measures the proportion of actual purchases detected. F1 is their harmonic mean. ROC-AUC evaluates positive-probability ranking across thresholds. Accuracy reports total correct classifications. These complementary measures expose trade-offs hidden by imbalance.')
    page()
    h('6. Cross-validation and selected tree')
    table([['Model','Best configuration','Mean CV F1','Fold SD','Train F1*']]+[
        [name,str(RESULTS['best_parameters'][name]),f'{m["CV_F1"]:.4f}',f'{m["CV_SD"]:.4f}',f'{TRAIN_F1[name]:.4f}'] for name,m in METRICS.items()
    ],[70,180,75,65,85])
    p('*Mean training-fold F1 for the selected configuration. All candidate scores are available in outputs/cv_results.csv. Fold SD describes dispersion across these five folds; it is not a confidence interval or a significance test. The best observed CV score can be optimistic after searching configurations.')
    p(f'{PREFERRED} is preferred by mean training CV F1. The selected tree has fitted depth {RESULTS["tree_depth"]} and {RESULTS["tree_leaves"]} leaves. The diagram below shows only its top three decision levels, so the ellipses do not denote a separately fitted shallow model.')
    fig('08_decision_tree',maxheight=290,caption='Figure 6. First three decision levels of the selected tree. Thresholds are rounded to five decimal places.')
    p('The tree diagram supports explanation through thresholds and branch outcomes. Simpler trees restrict the detail of the decision boundary. Greater training F1 without a corresponding validation improvement indicates overfitting; the full candidate table allows readers to examine that gap rather than assuming that the largest tree is best.')
    page()
    h('7. Held-out test results: Experiment A')
    table([['Model','Accuracy','Precision','Recall','F1','ROC-AUC']]+[
        [name]+[f'{m[k]:.4f}' for k in ['Accuracy','Precision','Recall','F1','ROC_AUC']] for name,m in METRICS.items()
    ],[85,78,78,78,78,78])
    p(f'The same {RESULTS["test_size"]:,} sessions, including {RESULTS["test_purchases"]} purchases, evaluate both frozen pipelines. The all-negative accuracy reference is {1-RESULTS["test_purchases"]/RESULTS["test_size"]:.4f}, with zero purchase recall and F1. Positive class = purchase. A is unchanged; Section 9 reports separately labelled exploratory sensitivities, not a test-driven revision of A.')
    fig('09_confusion_matrices',maxheight=205,caption='Figure 7. Rows are actual labels; columns are predicted labels. Counts reconcile to 2,466 for each model.')
    fig('10_roc_curves',maxheight=240,caption='Figure 8. ROC curves use positive-class probabilities. The diagonal indicates random ranking.')
    page()
    h('8. Interpretation and error analysis')
    fig('12_feature_importance',maxheight=235,caption='Figure 9. Impurity importance of the selected tree, summed across one-hot columns to the original predictor.')
    top=list(RESULTS['feature_importance'].items())[:3]
    p('The largest fitted-tree importances are '+', '.join(f'{name} ({value:.1%})' for name,value in top)+'. These shares describe total training impurity reduction. They can favour features with many split points; correlated predictors can share or mask importance. They do not quantify a causal effect or establish that a feature is available before checkout.')
    error_rows=[['Model','TN','FP','FN','TP','Missed purchases']]
    for name,cm in RESULTS['confusion_matrices'].items():
        tn,fp=cm[0]; fn,tp=cm[1]
        error_rows.append([name,tn,fp,fn,tp,f'{fn/(fn+tp):.1%}'])
    table(error_rows,[100,65,65,65,65,115])
    p('False negatives are purchasing sessions predicted as non-purchases. False positives are non-purchasing sessions flagged as purchases. A support or marketing intervention might treat these errors differently, but the dataset supplies no validated financial costs. The notebook compares median PageValues and ExitRates across correct predictions and error groups for the CV-preferred model as a post-evaluation diagnostic. These test summaries are not used to alter the models.')
    p('KNN relies on local examples and can struggle when irrelevant or one-hot dimensions weaken neighbourhood structure. The tree produces explicit rules and handles threshold interactions without scaling. Both can miss positive cases near overlapping class regions. Differences on this one test split describe the observed experiment; no formal claim of statistical superiority is made.')
    page()
    h('9. Sensitivity audit, discussion and conclusion')
    p('A is the original benchmark. B removes only PageValues, retaining A\'s split, five folds and grids. C retains all features and rows, splits exact-predictor groups 80/20 (seed 42), and uses five stratified group folds. Training CV F1 fixes configurations and algorithm preference before test scoring. B and C are exploratory sensitivities.')
    table([['Experiment / model','Accuracy','Precision','Recall','F1','ROC-AUC']]+[
        [('A original' if e.startswith('A:') else 'B no PageValues' if e.startswith('B:') else 'C grouped')+' / '+name]+
        [f'{SENSITIVITY[(e,name)][k]:.3f}' for k in ['Accuracy','Precision','Recall','F1','ROC_AUC']]
        for e in ['A: original','B: no PageValues','C: grouped records'] for name in ['KNN','Decision Tree']
    ],[145,66,66,66,66,66])
    sub('PageValues: strong dependence, potential leakage')
    bknn=SENSITIVITY[('B: no PageValues','KNN')]; btree=SENSITIVITY[('B: no PageValues','Decision Tree')]
    p(f'Removing PageValues reduces KNN F1 from {METRICS["KNN"]["F1"]:.3f} to {bknn["F1"]:.3f} and tree F1 from {METRICS["Decision Tree"]["F1"]:.3f} to {btree["F1"]:.3f}. B selects k={AUDIT["best_parameters"]["B: no PageValues"]["KNN"]["n_neighbors"]} and an unlimited-depth tree with leaf size 1. Its tree ROC-AUC ({btree["ROC_AUC"]:.3f}) is lower than KNN ({bknn["ROC_AUC"]:.3f}), despite higher F1. Both B accuracies fall below the all-negative reference.')
    p('Google defines Page Value through transaction/goal value and forward attribution [6,7]. Current-session future outcomes would leak information; a frozen historical value could be legitimate. The CSV lacks calculation windows and event timestamps, so pre-purchase availability is unverified and leakage is potential, not confirmed. The performance drop alone does not prove leakage.')
    sub('Duplicate sensitivity and interpretation')
    p(f'C retains all 12,330 rows with {GROUP_SPLIT["train_rows"]:,}/{GROUP_SPLIT["test_rows"]:,} train/test sessions and zero exact-group overlap in holdout and CV. It selects k={AUDIT["best_parameters"]["C: grouped records"]["KNN"]["n_neighbors"]}; tree depth 5, leaf size 1. Tree remains preferred by CV F1. Differences from A also reflect a changed holdout. Excluding A\'s 29 matched test rows leaves F1 unchanged because all were correctly classified negatives; this does not rule out effects on fitting or CV.')
    sub('Recommendation and conclusion')
    p(f'Retain A as a qualified offline comparison: {PREFERRED} is preferred by CV F1 ({BEST["CV_F1"]:.3f}). For pre-purchase use, exclude PageValues unless historical-only construction and availability are documented, and audit remaining full-session inputs. B is not a validated real-time replacement. Single-year data, one split and no timestamps limit generalization. Associations and impurity importance do not establish causation or intervention revenue gains. Full sensitivity CV results and predictions are supplied.')
    page()
    h('10. References and reproducibility')
    references=[
        '[1] Sakar, C. and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q. License: CC BY 4.0.',
        '[2] Scikit-learn developers. KNeighborsClassifier API documentation. https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html',
        '[3] Scikit-learn developers. DecisionTreeClassifier API documentation. https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html',
        '[4] Scikit-learn developers. Cross-validation: evaluating estimator performance. https://scikit-learn.org/stable/modules/cross_validation.html',
        '[5] Google Analytics. [UA] How Page Value is calculated (legacy). https://support.google.com/analytics/answer/2695658?hl=en',
        '[6] Google Analytics. [UA] Dimensions and metrics (legacy), Page Value attribution. https://support.google.com/analytics/answer/1033861?hl=en'
    ]
    for reference in references: p(reference)
    sub('Reproducibility record')
    p('The CSV is unchanged from the UCI archive; its SHA-256 digest is recorded. Every row is retained and seeds are 42. Original and sensitivity prediction CSVs preserve source indices, truth, predictions and probabilities. CV candidate tables retain training and validation scores. Notebook Section 11 records group counts, split checks and the PageValues investigation. The independent audit refit reproduced original predictions and all five test metrics, including ROC-AUC recalculated from probability ranks.')
    p('Install requirements.txt into a virtual environment. Run the notebook from its notebooks folder or the project root, top to bottom. Then run python reproduce_documents.py to rebuild this report and the presentation from outputs/results.json and figures. README.md provides exact commands. ')
    p('Executed environment: Python '+RESULTS['python']+'. '+', '.join(f'{k} {v}' for k,v in RESULTS['versions'].items())+'. The requirements file records tested package versions. Exact floating-point behaviour may vary slightly by platform.')
    sub('Assignment coverage')
    p('The project includes the dataset description, preprocessing and visualization, two machine learning methods, and comparative evaluation. Discussion, limitations, conclusions and references support the analysis. The deliverables comprise the executable notebook, this PDF report and the PowerPoint presentation, with the original dataset and reproducibility instructions.')
    doc=SimpleDocTemplate(str(ROOT/'report/Final_Report.pdf'),pagesize=(595.276,841.89),
                          rightMargin=56,leftMargin=56,topMargin=49,bottomMargin=62,
                          title=TITLE,author='')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

def rgb(hex_color): return RGBColor.from_string(hex_color.lstrip('#'))

def make_slides():
    prs=Presentation()
    prs.slide_width,prs.slide_height=Inches(13.333),Inches(7.5)
    prs.core_properties.title=TITLE
    prs.core_properties.author='';prs.core_properties.last_modified_by=''
    def text(slide,x,y,w,ht,value,size=22,bold=False,color=INK,align=None,rtl=False):
        shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(ht))
        tf=shape.text_frame
        tf.word_wrap=True
        tf.margin_left=tf.margin_right=Inches(.02)
        tf.margin_top=tf.margin_bottom=0
        for i,line in enumerate(value.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.text=line
            p.space_after=Pt(10)
            if align is not None: p.alignment=align
            if rtl: p._p.get_or_add_pPr().set('rtl','1')
            for run in p.runs:
                run.font.name='Arial';run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=rgb(color)
                if rtl:
                    rpr=run._r.get_or_add_rPr()
                    rpr.set('lang','ar-EG')
                    cs=OxmlElement('a:cs');cs.set('typeface','Arial');rpr.append(cs)
        return shape
    def slide(title,number,notes):
        s=prs.slides.add_slide(prs.slide_layouts[6])
        s.background.fill.solid();s.background.fill.fore_color.rgb=rgb('#F8FAFB')
        text(s,.6,.35,12,1,title,size=30,bold=True,color=NAVY)
        text(s,.6,7.07,11,.2,'Machine Learning | Online Shoppers',size=10,color='#627581')
        text(s,12.15,7.04,.5,.25,str(number),size=11,color='#627581')
        s.notes_slide.notes_text_frame.text=notes
        return s
    def picture(s,name,x,y,w,h):
        iw,ih=ImageReader(str(FIG/(name+'.png'))).getSize()
        scale=min(w/iw,h/ih)
        pw,ph=iw*scale,ih*scale
        s.shapes.add_picture(str(FIG/(name+'.png')),Inches(x+(w-pw)/2),Inches(y+(h-ph)/2),width=Inches(pw),height=Inches(ph))
    def chart(s,categories,series,x,y,w,h,percentage=False):
        data=CategoryChartData();data.categories=categories
        for name,values in series: data.add_series(name,values)
        ch=s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED,Inches(x),Inches(y),Inches(w),Inches(h),data).chart
        ch.has_legend=len(series)>1
        if ch.has_legend:ch.legend.position=XL_LEGEND_POSITION.BOTTOM;ch.legend.include_in_layout=False
        if ch.has_legend:
            ch.legend.font.name='Arial'
            ch.legend.font.size=Pt(14)
        ch.value_axis.minimum_scale=0
        ch.value_axis.maximum_scale=1 if percentage else None
        ch.value_axis.tick_labels.number_format='0%' if percentage else '0.0'
        ch.value_axis.tick_labels.font.size=Pt(14)
        ch.value_axis.tick_labels.font.name='Arial'
        ch.value_axis.major_gridlines.format.line.color.rgb=rgb('#D8E4E9')
        ch.value_axis.major_gridlines.format.line.width=Pt(.6)
        ch.category_axis.tick_labels.font.size=Pt(15)
        ch.category_axis.tick_labels.font.name='Arial'
        ch.plots[0].has_data_labels=True
        ch.plots[0].data_labels.number_format='0.0%' if percentage else '0.000'
        ch.plots[0].data_labels.font.size=Pt(14)
        ch.plots[0].data_labels.font.name='Arial'
        for i,series_obj in enumerate(ch.series):
            series_obj.format.fill.solid();series_obj.format.fill.fore_color.rgb=rgb([TEAL,ORANGE,'#637A50'][i%3])
        return ch
    s=slide('Online Shopping Purchase Intention',1,'Timing: 45 seconds. Introduce the project objective. The project compares exactly KNN and Decision Tree as an offline benchmark. Source: UCI dataset 468, https://doi.org/10.24432/C5F88Q.')
    text(s,.7,1.3,11.9,1.2,'Prediction Using K-Nearest Neighbours\nand Decision Tree Classification',size=29,bold=True,color=TEAL)
    text(s,.8,6.1,11.8,.5,'UCI Online Shoppers Purchasing Intention Dataset',size=20,color='#516572')
    s=slide('Problem and objectives',2,'Timing: 45 seconds. Define a session-level classification target. Purchases are a minority, so accuracy can hide errors. Explain that cross-validation selects the configurations and the test set measures final performance. No causal revenue claim is made.')
    text(s,.8,1.6,11.8,4.8,'Target: Revenue=True means the session ends in purchase\nUnderstand browsing behaviour and data quality\nCompare exactly two simple, explainable algorithms\nSelect configurations using purchase-class F1\nEvaluate on the same held-out sessions',size=27)
    s=slide('Dataset overview',3,'Timing: 55 seconds. Source: Sakar and Kastro (2018), UCI, https://doi.org/10.24432/C5F88Q, CC BY 4.0. The original CSV has 12,330 rows and 18 columns. Mention the distinct-user source description, retained duplicates, missingness and lack of timestamps in this file. This limits temporal evaluation.')
    text(s,.8,1.5,5.2,4.9,f'12,330 sessions\n17 predictors and Revenue target\n10 numeric + 7 categorical inputs\n1,908 purchases (15.47%)\nNo missing values\n{RESULTS["duplicate_rows"]} excess duplicates retained',size=25)
    picture(s,'01_target_distribution',6.1,1.55,6.45,4.65)
    text(s,6.25,6.3,6,.4,'Chart uses training sessions only',size=16,color='#516572')
    s=slide('Exploratory data analysis',4,'Timing: 60 seconds. All EDA uses training rows. Explain conversion denominators, the small Other visitor group and unequal month samples. PageValues and ExitRates show outcome associations. Differences are descriptive, not causal. The notebook contains seven EDA figures including distributions and a correlation heatmap.')
    picture(s,'04_visitor_conversion',.65,1.4,6,3.5)
    picture(s,'06_outcome_relationships',6.65,1.4,6,3.5)
    text(s,.9,5.25,11.5,1.1,'Visitor groups differ in observed conversion\nOutcome distributions overlap; associations do not imply causation',size=24)
    s=slide('Preprocessing and validation',5,'Timing: 60 seconds. Explain why operating-system and browser codes are nominal. Fit both encoding and scaling inside each training fold through Pipeline and ColumnTransformer. KNN scales numeric values; the tree does not. Five shared stratified folds shuffle with seed 42. The held-out test set is not used for EDA or selection. Reference: https://scikit-learn.org/stable/modules/cross_validation.html.')
    text(s,.8,1.55,11.8,4.9,'80/20 stratified split, random_state=42\nTraining: 9,864 sessions     Test: 2,466 sessions\nOne-hot encoding for seven categorical predictors\nStandardScaler for KNN numeric inputs\nUnscaled numeric inputs for the Decision Tree\nTraining-only 5-fold CV, selected by purchase F1',size=26)
    s=slide('K-Nearest Neighbours',6,'Timing: 55 seconds. KNN predicts using the majority among nearby transformed sessions. Uniform voting and Euclidean distance are fixed. Explain the need for scaling, the small-k/large-k trade-off and one-hot dimensions. Reference: https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html. Values come from outputs/results.json.')
    k=RESULTS['best_parameters']['KNN']['n_neighbors'];km=METRICS['KNN']
    text(s,.8,1.6,11.7,4.6,f'Majority vote among the k nearest training sessions\nGrid: k = 3, 5, 7, 11\nSelected k: {k}\nMean training CV F1: {km["CV_F1"]:.3f} (SD {km["CV_SD"]:.3f})\nHeld-out F1: {km["F1"]:.3f}     Recall: {km["Recall"]:.3f}\nDistance depends on scaling and feature representation',size=27)
    s=slide('Decision Tree',7,'Timing: 60 seconds. Gini splits reduce class impurity. max_depth and min_samples_leaf control overfitting. Show the first three decision levels only. The complete selected model may be deeper. Reference: https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html. All metrics come from notebook execution.')
    tp=RESULTS['best_parameters']['Decision Tree'];tm=METRICS['Decision Tree']
    text(s,.8,1.35,11.8,1.2,f'Selected depth limit: {tp["max_depth"]}     Minimum leaf size: {tp["min_samples_leaf"]}\nMean CV F1: {tm["CV_F1"]:.3f} (SD {tm["CV_SD"]:.3f})',size=24)
    picture(s,'08_decision_tree',.65,2.7,12,3.95)
    s=slide('Model comparison on held-out sessions',8,'Timing: 80 seconds. The algorithm preference was fixed from training CV F1 before test evaluation. Discuss precision, recall and F1 as positive-class measures. ROC-AUC uses probabilities. Confusion matrices reveal missed purchases and false alarms. Fold SD is not a confidence interval. Results are one random split, not proof of universal superiority.')
    chart(s,list(METRICS),[(label,[m[key] for m in METRICS.values()]) for label,key in [('Precision','Precision'),('Recall','Recall'),('F1','F1')]],.6,1.5,7.45,4.7,percentage=True)
    text(s,8.45,1.7,4.1,4.5,f'CV-preferred: {PREFERRED}\n\nROC-AUC\nKNN: {km["ROC_AUC"]:.3f}\nTree: {tm["ROC_AUC"]:.3f}\n\n2,466 shared test sessions',size=24)
    text(s,.9,6.35,11.6,.4,'Accuracy alone is insufficient for the 15.47% purchase class',size=19,color=TEAL)
    s=slide('Sensitivity audit and limitations',9,'Timing: 70 seconds. A is the unchanged original offline benchmark. B removes only PageValues, reuses the exact split and CV folds, and retunes on training data. C retains every row but prevents exact-predictor groups crossing holdout and stratified group CV boundaries. C uses a different test sample, so differences also reflect split variation. All three experiments prefer Decision Tree by training CV F1. B tree ROC-AUC is weaker than KNN, despite better F1. Google Page Value uses transaction/goal value with forward attribution, but the UCI calculation window is unknown: potential leakage, not confirmed. Retain A for qualified offline comparison; exclude PageValues for pre-purchase use unless historical-only availability is verified. Full-session inputs also need timing checks. There are 125 excess duplicates in 76 groups (201 member rows), consistent labels, and 29 original overlapping test rows in 22 groups, all non-purchases. Excluding these 29 from A leaves F1 unchanged. Sources: UCI DOI 10.24432/C5F88Q; https://support.google.com/analytics/answer/2695658?hl=en and https://support.google.com/analytics/answer/1033861?hl=en. No causal intervention effect is established.')
    picture(s,'12_feature_importance',.65,1.3,6,3.2)
    sensitivity_table=s.shapes.add_table(4,3,Inches(.85),Inches(4.7),Inches(5.55),Inches(1.55)).table
    values=[['Test F1','KNN','Tree']]+[[label,f'{SENSITIVITY[(experiment,"KNN")]["F1"]:.3f}',f'{SENSITIVITY[(experiment,"Decision Tree")]["F1"]:.3f}'] for label,experiment in [('A: original','A: original'),('B: no PageValues','B: no PageValues'),('C: grouped','C: grouped records')]]
    sensitivity_table.columns[0].width=Inches(3)
    sensitivity_table.columns[1].width=sensitivity_table.columns[2].width=Inches(1.275)
    for row_index,row in enumerate(values):
        for col_index,value in enumerate(row):
            cell=sensitivity_table.cell(row_index,col_index)
            cell.text=value
            cell.fill.solid();cell.fill.fore_color.rgb=rgb('#E3EEF2' if row_index==0 else '#F8FAFB')
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.name='Arial';run.font.size=Pt(17);run.font.bold=row_index==0;run.font.color.rgb=rgb(INK)
    text(s,7,1.55,5.5,4.9,'Strong PageValues dependence\nUnknown pre-purchase availability\nPotential leakage is unconfirmed\nGrouped split: no exact overlap\n29 original matches: no purchase\nAssociations do not prove causation',size=22)
    text(s,.85,6.4,11.6,.35,'Retain A as an offline benchmark; verify feature timing before practical use',size=18,color=TEAL)
    s=slide('Conclusion',10,'Timing: 45 seconds. Recap exactly two algorithms, the common protocol and the observed winner without claiming causality. Final deliverables include the executed notebook, PDF report, PowerPoint, unchanged CSV and reproducibility instructions. Recommend future independent temporal evaluation with prediction-time-safe features. Total planned speaking time is approximately 9 minutes 35 seconds. References: UCI DOI 10.24432/C5F88Q; scikit-learn KNeighborsClassifier, DecisionTreeClassifier and cross-validation documentation.')
    text(s,.85,1.55,11.5,4.9,f'{PREFERRED} is preferred by training CV purchase F1\nHeld-out F1: {BEST["F1"]:.3f}     ROC-AUC: {BEST["ROC_AUC"]:.3f}\nPrecision: {BEST["Precision"]:.3f}     Recall: {BEST["Recall"]:.3f}\nShared split, fold-level preprocessing, reproducible results\nNext study: timestamp-safe features and independent validation',size=28)
    prs.save(ROOT/'presentation/Presentation.pptx')

if __name__=='__main__':
    make_report()
    make_slides()
    print('Generated report/Final_Report.pdf and presentation/Presentation.pptx')
