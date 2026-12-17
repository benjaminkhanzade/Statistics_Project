#!/usr/bin/env python3
"""Reproducible inference for the age-65+ linked NACC subset."""
import itertools
import json
import math
import random
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import scipy
from scipy import stats
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, PageBreak, Spacer, Flowable

from phase1_analysis import chart_box, quantile
from phase2_analysis import read_csv, num, STATUS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'phase3'
FIG = ROOT / 'figures' / 'phase3'
SEED = 42
RESAMPLES = 10000


def load_records():
    uds = read_csv(ROOT / 'data' / 'udslong_imputed.csv')
    mri = read_csv(ROOT / 'data' / 'mriscanclean.csv')
    assert len({row['NACCID'] for row in uds}) == len(uds)
    assert len({row['NACCID'] for row in mri}) == len(mri)
    scans = {row['NACCID']: row for row in mri}
    records = []
    for row in uds:
        scan = scans.get(row['NACCID'])
        if scan is None:
            continue
        assert num(row['NACCUDSD']) == num(scan['NACCUDSD'])
        age, moca = num(row['NACCAGE']), num(row['MOCATOTS'])
        left, right = num(scan['LH_ENTORHINAL_GVOL']), num(scan['RH_ENTORHINAL_GVOL'])
        if age is None or age < 65:
            continue
        records.append({'age': age, 'moca': moca if moca is not None and 0 <= moca <= 30 else None,
                        'volume': (left + right) / 2 if left and right and left > 0 and right > 0 else None,
                        'group': int(float(row['NACCUDSD'])), 'sex': int(float(row['SEX']))})
    return records


def bootstrap_interval(values, statistic, generator):
    estimates = sorted(statistic(generator.choices(values, k=len(values))) for _ in range(RESAMPLES))
    return quantile(estimates, .025), quantile(estimates, .975)


def shapiro(values):
    result = stats.shapiro(values)
    return {'n': len(values), 'W': float(result.statistic), 'p_value': float(result.pvalue),
            'interpretation': 'Reject normality' if result.pvalue < .05 else 'Do not reject normality'}


def shift_interval(first, second):
    differences = sorted(left - right for left in first for right in second)
    combined = first + second
    counts = {}
    for value in combined:
        counts[value] = counts.get(value, 0) + 1
    size = len(combined)
    tie_term = sum(count ** 3 - count for count in counts.values())
    variance = len(first) * len(second) / 12 * (size + 1 - tie_term / (size * (size - 1)))
    cutoff = max(0, min((len(differences) - 1) // 2,
                        math.floor((len(differences) - stats.norm.ppf(.975) * math.sqrt(variance)) / 2)))
    return statistics.median(differences), differences[cutoff], differences[-cutoff-1]


def rank_comparison(first, second):
    result = stats.mannwhitneyu(first, second, alternative='two-sided', method='asymptotic', use_continuity=True)
    estimate, lower, upper = shift_interval(first, second)
    return {'test': 'Mann-Whitney U', 'n_first': len(first), 'n_second': len(second),
            'U': float(result.statistic), 'p': float(result.pvalue),
            'effect_size_rank_biserial': 2 * float(result.statistic) / (len(first) * len(second)) - 1,
            'hodges_lehmann_shift': estimate, 'median_difference_hodges_lehmann': estimate,
            'ci_lower': lower, 'ci_upper': upper,
            'ci_method': 'Approximate 95% Mann-Whitney inversion with tie-corrected normal variance; interval for pairwise shift, not necessarily median difference'}


def group_test(groups, variable, normality):
    arrays = [groups[code] for code in range(1, 5)]
    use_anova = variable == 'volume' and all(normality[str(code)]['p_value'] >= .05 for code in range(1, 5))
    levene = stats.levene(*arrays, center='median') if variable == 'volume' else None
    if use_anova and levene.pvalue < .05:
        use_anova = False
    result = stats.f_oneway(*arrays) if use_anova else stats.kruskal(*arrays)
    total = sum(map(len, arrays))
    output = {'test': 'One-way ANOVA' if use_anova else 'Kruskal-Wallis H',
              'statistic': float(result.statistic), 'p_value': float(result.pvalue), 'df': 3,
              'group_ns': {str(code): len(groups[code]) for code in groups},
              'group_medians': {str(code): statistics.median(groups[code]) for code in groups}, 'posthoc': []}
    if levene is not None:
        output['levene_median_centered'] = {'statistic': float(levene.statistic), 'p_value': float(levene.pvalue)}
    if use_anova:
        grand = statistics.mean(value for array in arrays for value in array)
        between = sum(len(array) * (statistics.mean(array) - grand) ** 2 for array in arrays)
        total_ss = sum((value - grand) ** 2 for array in arrays for value in array)
        output['effect_size_eta_squared'] = between / total_ss
        if result.pvalue < .05:
            tukey = stats.tukey_hsd(*arrays)
            intervals = tukey.confidence_interval()
            for first, second in itertools.combinations(range(4), 2):
                output['posthoc'].append({'pair': f'{first+1}vs{second+1}', 'n_first': len(arrays[first]),
                    'n_second': len(arrays[second]), 'mean_difference': float(tukey.statistic[first, second]),
                    'p_adjusted': float(tukey.pvalue[first, second]), 'ci_lower': float(intervals.low[first, second]),
                    'ci_upper': float(intervals.high[first, second]), 'significant': bool(tukey.pvalue[first, second] < .05)})
    else:
        output['H'] = float(result.statistic)
        output['effect_size_epsilon_squared'] = (float(result.statistic) - 3) / (total - 4)
        if result.pvalue < .05:
            for first, second in itertools.combinations(range(1, 5), 2):
                comparison = rank_comparison(groups[first], groups[second])
                comparison.update({'pair': f'{first}vs{second}', 'p_adjusted': min(1., comparison['p'] * 6),
                                   'significant': comparison['p'] < .05 / 6})
                output['posthoc'].append(comparison)
    return output


def correlation(records, first, second, label):
    pairs = [(row[first], row[second]) for row in records if row[first] is not None and row[second] is not None]
    rho, p_value = stats.spearmanr([pair[0] for pair in pairs], [pair[1] for pair in pairs])
    if len(pairs) > 3 and abs(rho) < 1:
        z = math.atanh(rho)
        margin = stats.norm.ppf(.975) / math.sqrt(len(pairs)-3)
        lower, upper = math.tanh(z-margin), math.tanh(z+margin)
    else:
        lower, upper = None, None
    return {'variables': label, 'method': 'Spearman', 'n': len(pairs), 'rho': float(rho),
            'p_value': float(p_value), 'ci_lower': lower, 'ci_upper': upper,
            'ci_method': 'Approximate Fisher z interval; limited accuracy for small samples and ties'}


def stratified_analyses(records):
    generator = random.Random(SEED + 1)
    sex_results = {}
    for code, label in ((1, 'Male'), (2, 'Female')):
        subset = [row for row in records if row['sex'] == code and row['moca'] is not None]
        arrays = [[row['moca'] for row in subset if row['group'] == group] for group in STATUS]
        result = stats.kruskal(*arrays)
        sex_results[label] = {'n': len(subset), 'group_ns': {str(group): len(array) for group, array in zip(STATUS, arrays)},
                              'H': float(result.statistic), 'df': 3, 'p_value': float(result.pvalue)}
    def rank_effect(first, second):
        return 2 * float(stats.mannwhitneyu(first, second, method='asymptotic').statistic) / (len(first)*len(second)) - 1
    contrast = {group: [row for row in records if row['group'] == group and row['sex'] in (1,2) and row['moca'] is not None] for group in (1,4)}
    def heterogeneity(rows):
        effects = []
        for sex in (1,2):
            first = [row['moca'] for row in rows[1] if row['sex'] == sex]
            second = [row['moca'] for row in rows[4] if row['sex'] == sex]
            effects.append(rank_effect(first, second))
        return effects[0] - effects[1], effects
    observed, effects = heterogeneity(contrast)
    exceed = 0
    for _ in range(2000):
        permuted = {}
        for group, rows in contrast.items():
            sexes = [row['sex'] for row in rows]; generator.shuffle(sexes)
            permuted[group] = [{'sex': sex, 'moca': row['moca']} for row, sex in zip(rows, sexes)]
        difference, _ = heterogeneity(permuted)
        exceed += abs(difference) >= abs(observed) - 1e-12
    sex_results['interaction_normal_vs_dementia'] = {'method': 'Two-sided permutation test of male-minus-female rank-biserial contrast; sex labels shuffled within status group',
        'male_rank_biserial': effects[0], 'female_rank_biserial': effects[1], 'difference': observed,
        'permutations': 2000, 'seed': SEED+1, 'p_value': (exceed+1)/2001}
    age_results = {}
    for label, predicate in [('65-74', lambda age: age < 75), ('75+', lambda age: age >= 75)]:
        age_results[label] = correlation([row for row in records if predicate(row['age'])], 'moca', 'volume', 'MoCA vs volume')
    first, second = age_results['65-74'], age_results['75+']
    difference_z = (math.atanh(first['rho']) - math.atanh(second['rho'])) / math.sqrt(1/(first['n']-3)+1/(second['n']-3))
    age_results['heterogeneity'] = {'method': 'Approximate Fisher z comparison of independent Spearman correlations; ties may affect accuracy',
                                    'z': difference_z, 'p_value': float(2*stats.norm.sf(abs(difference_z)))}
    valid = [row for row in records if row['volume'] is not None and row['group'] in STATUS]
    volumes = [row['volume'] for row in valid]
    cuts = [quantile(volumes, fraction) for fraction in (1/3, .5, 2/3)]
    sensitivity = {'method': 'MCI/dementia prevalence at or below versus above each volume cutpoint; ties assigned below', 'contrasts': []}
    for fraction, cut in zip(('lower tertile','median','upper tertile'), cuts):
        lower = [row for row in valid if row['volume'] <= cut]; upper = [row for row in valid if row['volume'] > cut]
        lower_count = sum(row['group'] in (3,4) for row in lower); upper_count = sum(row['group'] in (3,4) for row in upper)
        sensitivity['contrasts'].append({'cutpoint': fraction, 'volume_mm3': cut, 'lower_n': len(lower), 'upper_n': len(upper),
                                        'lower_cases': lower_count, 'upper_cases': upper_count,
                                        'lower_prevalence': lower_count/len(lower), 'upper_prevalence': upper_count/len(upper),
                                        'prevalence_difference': lower_count/len(lower)-upper_count/len(upper)})
    return sex_results, age_results, sensitivity


def scatter(records, path):
    pairs = [row for row in records if row['moca'] is not None and row['volume'] is not None]
    low, high = min(row['volume'] for row in pairs), max(row['volume'] for row in pairs)
    palette = {1:'#247ba0', 2:'#e09f3e', 3:'#7b5ea7', 4:'#d1495b'}
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="560" viewBox="0 0 900 560">',
               '<rect width="900" height="560" fill="#ffffff"/>',
               '<text x="450" y="35" text-anchor="middle" font-size="20">MoCA and entorhinal volume by cognitive status</text>']
    for tick in range(5):
        x = 90 + 740*tick/4
        y = 470 - 380*tick/4
        content.extend([f'<line x1="{x}" y1="90" x2="{x}" y2="470" stroke="#e5eaf0"/>',
                        f'<line x1="90" y1="{y}" x2="830" y2="{y}" stroke="#e5eaf0"/>',
                        f'<text x="{x}" y="492" text-anchor="middle" font-size="12">{low+(high-low)*tick/4:.0f}</text>',
                        f'<text x="80" y="{y+4}" text-anchor="end" font-size="12">{30*tick/4:.1f}</text>'])
    for row in pairs:
        x = 90 + 740 * (row['volume']-low)/(high-low)
        y = 470 - 380 * row['moca']/30
        content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="{palette[row["group"]]}" fill-opacity="0.55"/>')
    for index, code in enumerate(STATUS):
        content.append(f'<text x="{120+190*index}" y="70" text-anchor="middle" font-size="12" fill="{palette[code]}">{escape(STATUS[code])}</text>')
    content.extend(['<text x="450" y="535" text-anchor="middle" font-size="14">Bilateral mean volume (mm3)</text>',
                    '<text transform="translate(20,280) rotate(-90)" text-anchor="middle" font-size="14">MOCATOTS</text>', '</svg>'])
    path.write_text('\n'.join(content), encoding='utf-8')


def build_report(result):
    import xml.etree.ElementTree as ET
    import re
    class SVG(Flowable):
        def __init__(self, path):
            super().__init__(); self.root = ET.parse(path).getroot()
            view = [float(value) for value in self.root.attrib['viewBox'].split()]
            self.scale = min(165*mm/view[2], 95*mm/view[3]); self.width = view[2]*self.scale; self.height = view[3]*self.scale
        def draw(self):
            canvas = self.canv; canvas.saveState(); canvas.translate(0, self.height); canvas.scale(self.scale, -self.scale)
            for element in self.root:
                attr = element.attrib; tag = element.tag.rsplit('}', 1)[-1]
                def color(name, default=None):
                    value = attr.get(name, default)
                    return colors.HexColor(value) if value and value.startswith('#') else None
                fill, stroke = color('fill'), color('stroke')
                if fill: canvas.setFillColor(fill)
                if stroke: canvas.setStrokeColor(stroke)
                canvas.setLineWidth(float(attr.get('stroke-width', 1)))
                if tag == 'rect' and attr.get('width', '').replace('.', '', 1).isdigit():
                    canvas.rect(float(attr.get('x',0)), float(attr.get('y',0)), float(attr['width']), float(attr['height']), fill=int(bool(fill)), stroke=int(bool(stroke)))
                elif tag == 'line' and stroke:
                    canvas.line(float(attr['x1']),float(attr['y1']),float(attr['x2']),float(attr['y2']))
                elif tag == 'circle' and fill:
                    canvas.circle(float(attr['cx']),float(attr['cy']),float(attr['r']), fill=1,stroke=0)
                elif tag == 'text' and element.text:
                    transform = attr.get('transform',''); match = re.search(r'translate\(([\d.]+),([\d.]+)\)', transform)
                    x,y = (float(match.group(1)),float(match.group(2))) if match else (float(attr.get('x',0)),float(attr.get('y',0)))
                    canvas.saveState(); canvas.translate(x,y)
                    if 'rotate(-90)' in transform: canvas.rotate(90)
                    canvas.scale(1,-1); canvas.setFillColor(fill or colors.black); canvas.setFont('Helvetica',float(attr.get('font-size',12)))
                    anchor = attr.get('text-anchor'); draw = canvas.drawCentredString if anchor == 'middle' else canvas.drawRightString if anchor == 'end' else canvas.drawString
                    draw(0,0,element.text); canvas.restoreState()
            canvas.restoreState()
    styles = getSampleStyleSheet(); story=[]
    def paragraph(value, style='BodyText'):
        story.extend([Paragraph(value, styles[style]), Spacer(1, 4*mm)])
    def table(headers, rows, widths):
        item = Table([headers] + rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
        item.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#176b87')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTSIZE',(0,0),(-1,-1),7),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#dce5eb')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eef5f8')]),('ALIGN',(1,1),(-1,-1),'RIGHT'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.extend([item, Spacer(1,4*mm)])
    def fmt(value): return 'NA' if value is None else f'{value:.3g}'
    paragraph('Phase 3: Hypothesis Testing and Confidence Intervals', 'Title')
    paragraph('Study Design &amp; Methods', 'Heading2')
    paragraph(f"The linked cohort contains {result['design']['n']} participants aged 65 or older. Bilateral volume is the mean of positive left and right values. MoCA scores outside 0–30 are excluded. Tests are two-sided, alpha=0.05. Python {sys.version.split()[0]}, SciPy {scipy.__version__}, ReportLab {reportlab.Version}. Bootstrap percentile intervals use {RESAMPLES:,} resamples and seed {SEED}.")
    paragraph('Normality Assessment', 'Heading2')
    for name, item in result['normality_assessment']['overall'].items():
        paragraph(f"{name}: Shapiro-Wilk W={item['W']:.3f}, p={fmt(item['p_value'])}, n={item['n']}; {item['interpretation']}. Shapiro-Wilk is sensitive to departures at large sample sizes; failure to reject is not proof of normality.")
    table(['Volume group','n','W','p'], [[STATUS[int(code)],str(item['n']),fmt(item['W']),fmt(item['p_value'])] for code,item in result['normality_assessment']['volume_by_group'].items()], [72*mm,25*mm,30*mm,35*mm])
    paragraph('Group Comparisons', 'Heading2')
    for key, label in [('group_comparison_moca','MoCA'),('group_comparison_volume','Volume')]:
        item=result[key]
        effect=item.get('effect_size_epsilon_squared', item.get('effect_size_eta_squared'))
        paragraph(f"{label}: {item['test']}, statistic={item['statistic']:.3f}, df=3, p={fmt(item['p_value'])}, effect size={effect:.3f}. Group sizes: " + ', '.join(f"{code}: {count}" for code,count in item['group_ns'].items()) + '.')
        story.append(SVG(FIG/('moca_by_group_boxplot.svg' if key.endswith('moca') else 'volume_by_group_boxplot.svg')))
    paragraph('Post-hoc Pairwise Tests', 'Heading2')
    paragraph('Six pairwise tests follow each significant omnibus test. For rank tests, p-values are Bonferroni adjusted and the unadjusted threshold is 0.00833. Shift intervals are approximate marginal 95% intervals and are not multiplicity-adjusted.')
    for key,label in [('group_comparison_moca','MoCA'),('group_comparison_volume','Volume')]:
        rows=[]
        for item in result[key]['posthoc']:
            rows.append([item['pair'],f"{item['n_first']}/{item['n_second']}",fmt(item.get('U',item.get('mean_difference'))),fmt(item.get('p')),fmt(item['p_adjusted']),f"{fmt(item['ci_lower'])} to {fmt(item['ci_upper'])}"])
        paragraph(label, 'Heading3')
        if rows: table(['Pair','n1/n2','U or diff.','p','adjusted p','95% CI'],rows,[22*mm,25*mm,25*mm,22*mm,28*mm,40*mm])
        else: paragraph('Omnibus test not significant; post-hoc tests were not performed.')
    paragraph('Correlation Analysis', 'Heading2')
    paragraph('Spearman correlations use pairwise complete observations. Fisher z intervals are approximate, especially for small groups and ties; p-values are asymptotic and exploratory.')
    table(['Comparison','n','rho','p','95% CI'],[[item['variables'],str(item['n']),fmt(item['rho']),fmt(item['p_value']),f"{fmt(item['ci_lower'])} to {fmt(item['ci_upper'])}"] for item in result['correlations']],[68*mm,16*mm,20*mm,23*mm,35*mm])
    story.append(SVG(FIG/'moca_volume_scatter_by_group.svg'))
    paragraph('Confidence Intervals', 'Heading2')
    paragraph('MoCA intervals estimate group medians. Volume intervals estimate group means; group-specific Shapiro-Wilk results determine t or percentile bootstrap intervals. The normal-group MoCA bootstrap interval collapses to a single value because of ties; it should not be interpreted as zero uncertainty.')
    table(['Group','Measure','n','Estimate','95% CI','Width'],[[str(item['group']),item['variable'],str(item['n']),fmt(item['value']),f"{fmt(item['ci_lower'])} to {fmt(item['ci_upper'])}",fmt(item['ci_width'])] for item in result['confidence_intervals']],[17*mm,38*mm,14*mm,25*mm,48*mm,20*mm])
    paragraph('Key Clinical Contrasts', 'Heading2')
    paragraph('Positive shifts and rank-biserial effects mean the first group tends to have higher values. The Hodges-Lehmann estimator is the median of all between-group pairwise differences; it is not generally the difference of group medians. Its interval assumes a common shift for that interpretation.')
    table(['Contrast','n1/n2','U','p','rank biserial','Shift (95% CI)'],[[name.replace('_',' '),f"{item['n_first']}/{item['n_second']}",fmt(item['U']),fmt(item['p']),fmt(item['effect_size_rank_biserial']),f"{fmt(item['hodges_lehmann_shift'])} ({fmt(item['ci_lower'])}, {fmt(item['ci_upper'])})"] for name,item in result['key_contrasts'].items()],[46*mm,22*mm,20*mm,20*mm,24*mm,40*mm])
    paragraph('Stratified and Sensitivity Analyses', 'Heading2')
    sex=result['stratified_analysis_sex']; interaction=sex['interaction_normal_vs_dementia']
    paragraph(f"MoCA Kruskal-Wallis: males H={sex['Male']['H']:.2f}, p={fmt(sex['Male']['p_value'])}, n={sex['Male']['n']}; females H={sex['Female']['H']:.2f}, p={fmt(sex['Female']['p_value'])}, n={sex['Female']['n']}. A 2,000-permutation test of sex heterogeneity in the normal-versus-dementia rank-biserial contrast gives male minus female={interaction['difference']:.3f}, p={fmt(interaction['p_value'])}. This assesses one contrast, not a global four-group interaction.")
    age=result['stratified_analysis_age']; paragraph(f"MoCA-volume Spearman rho: age 65–74 = {age['65-74']['rho']:.3f} (n={age['65-74']['n']}), age 75+ = {age['75+']['rho']:.3f} (n={age['75+']['n']}); approximate Fisher comparison p={fmt(age['heterogeneity']['p_value'])}. These exploratory tests are not multiplicity adjusted.")
    table(['Volume cut','mm3','Lower n','Upper n','Lower rate','Upper rate'],[[item['cutpoint'],fmt(item['volume_mm3']),str(item['lower_n']),str(item['upper_n']),fmt(item['lower_prevalence']),fmt(item['upper_prevalence'])] for item in result['sensitivity_volume_cutpoint']['contrasts']],[32*mm,24*mm,24*mm,24*mm,29*mm,29*mm])
    paragraph('Rates are the observed proportions classified as MCI or dementia below and above each cutpoint. The cutpoints and comparisons are exploratory; they do not establish predictive performance.')
    paragraph('Interpretation &amp; Limitations', 'Heading2')
    normal=result['key_contrasts']['normal_vs_dementia_moca']; mci=result['key_contrasts']['mci_vs_dementia_moca']; overall=result['correlations'][0]
    paragraph(f"The normal and dementia groups have MoCA medians of {result['group_comparison_moca']['group_medians']['1']:.1f} and {result['group_comparison_moca']['group_medians']['4']:.1f} points. The estimated normal-minus-dementia pairwise shift is {normal['hodges_lehmann_shift']:.1f} points (95% CI {normal['ci_lower']:.1f} to {normal['ci_upper']:.1f}); the MCI-minus-dementia shift is {mci['hodges_lehmann_shift']:.1f} points (95% CI {mci['ci_lower']:.1f} to {mci['ci_upper']:.1f}). Overall MoCA and volume have a positive Spearman association (rho={overall['rho']:.3f}); the analysis does not establish the clinical importance of these differences.")
    paragraph('Associations and group differences do not establish causation. Statistical significance does not establish clinical importance. This selected observational clinical/research sample is not representative of all older adults; survivor and selection biases are possible. UDS and MRI dates and the imputation procedure are unavailable. Status is related to cognitive assessment, so group comparisons are not independent diagnostic validation. Group 2 is small, limiting rank-test approximations and confidence-interval precision. Tests of within-group normality and exploratory correlations are not corrected for multiplicity. Results are unadjusted for age, sex, education, and other potential confounders.')
    doc=SimpleDocTemplate(str(OUT/'report_phase3.pdf'),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=20*mm,bottomMargin=20*mm,title='Phase 3: Hypothesis Testing and Confidence Intervals')
    doc.build(story)


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    records = load_records(); generator = random.Random(SEED)
    groups = {variable: {code: [row[variable] for row in records if row['group'] == code and row[variable] is not None] for code in STATUS} for variable in ('moca','volume')}
    overall = {name: shapiro([row[key] for row in records if row[key] is not None]) for name,key in [('MOCATOTS','moca'),('Volume','volume')]}
    normality = {str(code): shapiro(groups['volume'][code]) for code in STATUS}
    comparisons = {variable: group_test(groups[variable], variable, normality) for variable in groups}
    correlations = [correlation(records,'moca','volume','MoCA vs volume')]
    correlations.extend(correlation([row for row in records if row['group'] == code], 'moca','volume', f'MoCA vs volume: group {code}') for code in STATUS)
    correlations.extend([correlation(records,'moca','age','MoCA vs age'),correlation(records,'volume','age','Volume vs age')])
    intervals=[]
    for code in STATUS:
        for variable in ('moca','volume'):
            values=groups[variable][code]; measure=statistics.median if variable == 'moca' else statistics.mean
            if variable == 'volume' and normality[str(code)]['p_value'] >= .05:
                estimate=measure(values); margin=stats.t.ppf(.975,len(values)-1)*stats.sem(values); lower,upper=estimate-margin,estimate+margin; method='Student t interval'
            else:
                estimate=measure(values); lower,upper=bootstrap_interval(values,measure,generator); method=f'percentile bootstrap (n={RESAMPLES}, seed={SEED})'
            intervals.append({'group':code,'variable':'MOCATOTS' if variable == 'moca' else 'Volume (mm3)', 'n':len(values), 'estimate':'median' if variable == 'moca' else 'mean', 'value':estimate,'ci_lower':lower,'ci_upper':upper,'ci_width':upper-lower,'method':method})
    contrasts={}
    for first,label in [(1,'normal'),(3,'mci')]:
        for variable in ('moca','volume'):
            contrasts[f'{label}_vs_dementia_{variable}']=rank_comparison(groups[variable][first],groups[variable][4])
    sex_results, age_results, sensitivity = stratified_analyses(records)
    result={'design':{'phase':3,'purpose':'hypothesis testing and confidence intervals','primary_comparisons':'4-group cognitive status differences','n':len(records),'alpha':.05,'multiple_comparison_correction':'Bonferroni for rank post-hoc tests; Tukey HSD for ANOVA','non_parametric_rationale':'MoCA is bounded and left-skewed; see Shapiro-Wilk results','seed':SEED,'bootstrap_resamples':RESAMPLES,'software':{'python':sys.version.split()[0],'scipy':scipy.__version__,'reportlab':reportlab.Version},'volume_definition':'mean of positive left and right volumes in mm3'}, 'normality_assessment':{'overall':overall,'volume_by_group':normality},'group_comparison_moca':comparisons['moca'],'group_comparison_volume':comparisons['volume'],'correlations':correlations,'confidence_intervals':intervals,'key_contrasts':contrasts,'stratified_analysis_sex':sex_results,'stratified_analysis_age':age_results,'sensitivity_volume_cutpoint':sensitivity}
    chart_box([(STATUS[code],groups['moca'][code]) for code in STATUS],'MOCATOTS by cognitive status',FIG/'moca_by_group_boxplot.svg','MOCATOTS score')
    chart_box([(STATUS[code],groups['volume'][code]) for code in STATUS],'Entorhinal volume by cognitive status',FIG/'volume_by_group_boxplot.svg','Bilateral mean volume (mm3)')
    scatter(records,FIG/'moca_volume_scatter_by_group.svg')
    (OUT/'phase3_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    build_report(result)
    print(f"Phase 3: {len(records)} participants; results in {OUT}")


if __name__ == '__main__':
    main()
